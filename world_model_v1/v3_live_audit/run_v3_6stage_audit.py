#!/usr/bin/env python3
"""
V3 6-Stage Live Audit & Zero-Hallucination Evidence Verifier
============================================================
自動化實機觀察、6 階段推進／倒退追蹤、5 大卡點偵測存證、
以及防毒化下輪訓練資料 (--export-hard-examples) 匯出腳本。

- 透過 127.0.0.1:8766 全程監控 GET /api/v22/status
- 定時抓取乾淨無遮罩原圖 GET /api/frame.jpg
- 自動開關 POST /api/v22/record/start 與 POST /api/v22/record/stop
- 偵測 5 類卡點：同階段停滯、未點火、勾鎖/複製遙控器卡死、高動態撞牆、進錯選單
- 內建嚴格「零幻覺逐階段證據檢核器」：每個階段必須同時具備真實狀態 + 乾淨畫面 + 位移/GPS/選單硬證據才能標 PASS
- 純 Python 標準庫實作，零外部相依，內建 --self-test 單元自檢。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RUNS_DIR = PROJECT_ROOT / "world_model_v1" / "v3_live_audit" / "runs"
DEFAULT_HARD_EXAMPLES_DIR = PROJECT_ROOT / "world_model_v1" / "v3_hard_examples"

STAGES: List[Dict[str, Any]] = [
    {
        "index": 0,
        "id": "find_car",
        "title_zh": "1. 找車",
        "aliases": ("find_car", "scan_surroundings"),
        "stall_sec": 22.0,
    },
    {
        "index": 1,
        "id": "approach_car",
        "title_zh": "2. 貼近車門",
        "aliases": ("approach_car",),
        "stall_sec": 18.0,
    },
    {
        "index": 2,
        "id": "enter_and_hotwire",
        "title_zh": "3. 上車/勾鎖/點火",
        "aliases": ("enter_and_hotwire", "enter_car", "hotwire"),
        "stall_sec": 16.0,
    },
    {
        "index": 3,
        "id": "mark_paynspray_map",
        "title_zh": "4. 地圖標記噴漆店",
        "aliases": ("mark_paynspray_map",),
        "stall_sec": 38.0,
    },
    {
        "index": 4,
        "id": "drive_to_paynspray",
        "title_zh": "5. 開車赴噴漆店",
        "aliases": ("drive_to_paynspray", "drive_cruise"),
        "stall_sec": 22.0,
    },
    {
        "index": 5,
        "id": "sell_car_menu",
        "title_zh": "6. 噴漆店賣車",
        "aliases": ("sell_car_menu",),
        "stall_sec": 28.0,
    },
]

STAGE_BY_ID: Dict[str, Dict[str, Any]] = {s["id"]: s for s in STAGES}
ALIAS_TO_STAGE_ID: Dict[str, str] = {}
for _st in STAGES:
    for _al in _st["aliases"]:
        ALIAS_TO_STAGE_ID[_al] = _st["id"]

VEHICLE_DET_LABELS = frozenset({
    "car", "vehicle", "truck", "suv", "van", "bus", "taxi", "police_car",
    "motorcycle", "sedan", "pickup", "coupe", "wagon",
})


def canonical_stage_id(raw_node: str, active_index: Optional[int] = None) -> str:
    key = (raw_node or "").strip().lower()
    if key in ALIAS_TO_STAGE_ID:
        return ALIAS_TO_STAGE_ID[key]
    if key:
        return key
    if active_index is not None and 0 <= active_index < len(STAGES):
        return STAGES[active_index]["id"]
    return "unknown"


def stage_index_of(stage_id: str) -> int:
    st = STAGE_BY_ID.get(stage_id)
    return int(st["index"]) if st is not None else -1


def is_valid_jpeg_bytes(data: bytes, min_bytes: int = 512) -> bool:
    return bool(data) and len(data) >= min_bytes and data[:2] == b"\xff\xd8"


def is_valid_jpeg_file(path: Path, min_bytes: int = 512) -> bool:
    try:
        if not path.is_file():
            return False
        if path.stat().st_size < min_bytes:
            return False
        with path.open("rb") as fh:
            head = fh.read(2)
        return head == b"\xff\xd8"
    except OSError:
        return False


def utc_iso(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_controls(status: Dict[str, Any]) -> Dict[str, Any]:
    act_c = status.get("actCont") or {}
    raw_a = status.get("rawAct") or {}
    # actCont uses int16 (-32767..32767) and uint8 (0..255); rawAct uses floats (-1..1 / 0..1)
    if act_c:
        lx = float(act_c.get("lx") or 0.0) / 32767.0
        ly = float(act_c.get("ly") or 0.0) / 32767.0
        rx = float(act_c.get("rx") or 0.0) / 32767.0
        ry = float(act_c.get("ry") or 0.0) / 32767.0
        r2 = float(act_c.get("r2") or 0.0) / 255.0
        l2 = float(act_c.get("l2") or 0.0) / 255.0
        keys = list(act_c.get("activeKeys") or [])
    else:
        lx = float(raw_a.get("lx") or 0.0)
        ly = float(raw_a.get("ly") or 0.0)
        rx = float(raw_a.get("rx") or 0.0)
        ry = float(raw_a.get("ry") or 0.0)
        r2 = float(raw_a.get("r2") or 0.0)
        l2 = float(raw_a.get("l2") or 0.0)
        keys = []
    return {
        "lx": round(max(-1.0, min(1.0, lx)), 3),
        "ly": round(max(-1.0, min(1.0, ly)), 3),
        "rx": round(max(-1.0, min(1.0, rx)), 3),
        "ry": round(max(-1.0, min(1.0, ry)), 3),
        "r2": round(max(0.0, min(1.0, r2)), 3),
        "l2": round(max(0.0, min(1.0, l2)), 3),
        "activeKeys": keys,
    }


def _has_vehicle_detection(status: Dict[str, Any]) -> bool:
    dets = status.get("detections") or []
    for det in dets:
        lbl = str(det.get("label") or "").strip().lower()
        conf = float(det.get("conf") or 0.0)
        if conf >= 0.25 and (lbl in VEHICLE_DET_LABELS or "car" in lbl or "veh" in lbl or "truck" in lbl):
            return True
    return False


def _depth_lcr(status: Dict[str, Any]) -> Tuple[float, float, float]:
    lcr = status.get("depthClearanceLCR") or [0.85, 0.85, 0.85]
    if isinstance(lcr, list) and len(lcr) >= 3:
        return (float(lcr[0]), float(lcr[1]), float(lcr[2]))
    return (0.85, 0.85, 0.85)


def sanitize_hard_example_record(record: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Anti-poisoning guard (V3 Red-Team #182):
    - Ensures expectedAction is a corrected valid action (NEVER echoes raw bad VLM actions).
    - Blocks photo_mode+triangle and non-search map_menu+dpad_right poison labels.
    - Guarantees rawVlmAction & verified fields are explicitly populated.
    """
    rec = dict(record)
    gt_s1 = str(rec.get("groundTruthS1") or "").strip().lower()
    sub = str(rec.get("subLabel") or "").strip().lower()
    exp = dict(rec.get("expectedAction") or {})
    btn = str(exp.get("button") or "none").strip().lower()
    note = str(rec.get("note") or "")

    if not gt_s1 or gt_s1 == "unknown":
        return None, "missing_ground_truth_s1"

    if "photo_mode" in sub and btn == "triangle":
        exp["button"] = "circle"
        note = f"{note} | [PHOTO_MODE_GUARD] 修正禁止的 triangle -> circle"

    if (gt_s1 == "map" or "map_menu" in sub or "wrong_menu" in sub) and btn == "dpad_right":
        if not any(k in note.lower() for k in ("搜尋噴漆店", "找商店", "設定目的地", "search map")):
            exp["button"] = "circle"
            note = f"{note} | [EXPLORE_MAP_EXIT_GUARD] 修正禁止的 dpad_right -> circle"

    rec["expectedAction"] = {
        "button": str(exp.get("button") or "none").strip().lower(),
        "lx": round(float(exp.get("lx") or 0.0), 3),
        "ly": round(float(exp.get("ly") or 0.0), 3),
        "r2": round(float(exp.get("r2") or 0.0), 3),
        "l2": round(float(exp.get("l2") or 0.0), 3),
    }
    rec["note"] = note.strip()
    rec.setdefault("rawVlmAction", "")
    rec["verified"] = bool(rec.get("verified", True))
    return rec, None


class LiveHTTPClient:
    """Zero-dependency HTTP client for 127.0.0.1:8766."""

    def __init__(self, base_url: str, timeout: float = 2.5) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def get_json(self, path: str) -> Tuple[int, Dict[str, Any]]:
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return resp.status, json.loads(raw)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace") if e.fp else ""
            try:
                return e.code, json.loads(body)
            except Exception:
                return e.code, {"ok": False, "error": body or str(e)}
        except Exception as exc:
            return 0, {"ok": False, "error": str(exc)}

    def post_json(self, path: str, payload: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload or {}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=max(self.timeout, 5.0)) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return resp.status, json.loads(raw)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace") if e.fp else ""
            try:
                return e.code, json.loads(body)
            except Exception:
                return e.code, {"ok": False, "error": body or str(e)}
        except Exception as exc:
            return 0, {"ok": False, "error": str(exc)}

    def get_bytes(self, path: str) -> Tuple[int, bytes]:
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, b""
        except Exception:
            return 0, b""


@dataclass
class StageEvidenceBucket:
    stage_id: str
    title_zh: str
    entered: bool = False
    first_ts: Optional[float] = None
    last_ts: Optional[float] = None
    total_samples: int = 0
    valid_samples: int = 0
    s1_counts: Dict[str, int] = field(default_factory=dict)
    frame_paths: List[str] = field(default_factory=list)
    max_motion_ema: float = 0.0
    max_veh_frac: float = 0.0
    max_lower_center_veh_frac: float = 0.0
    vehicle_det_samples: int = 0
    camera_scan_samples: int = 0
    in_vehicle_samples: int = 0
    max_in_vehicle_streak: int = 0
    cur_in_vehicle_streak: int = 0
    qte_active_samples: int = 0
    hotwire_cleared_samples: int = 0
    post_ignition_motion_max: float = 0.0
    map_or_menu_samples: int = 0
    gps_true_samples: int = 0
    has_road_samples: int = 0
    driving_motion_samples: int = 0
    sell_menu_samples: int = 0
    completed_signal: bool = False
    exited_to_next: bool = False
    exited_to_stage: str = ""
    regressed_out_count: int = 0

    def record_sample(self, ts: float, status: Dict[str, Any]) -> None:
        self.entered = True
        if self.first_ts is None:
            self.first_ts = ts
        self.last_ts = ts
        self.total_samples += 1

        is_valid = bool(status.get("valid", False)) or (
            bool(status.get("ready", False)) and str(status.get("s1State") or "unknown") != "unknown"
        )
        if is_valid:
            self.valid_samples += 1

        s1 = str(status.get("s1State") or "unknown").lower()
        self.s1_counts[s1] = self.s1_counts.get(s1, 0) + 1

        motion = float(status.get("motionEma") or 0.0)
        if motion > self.max_motion_ema:
            self.max_motion_ema = motion

        veh_frac = float(status.get("vehFrac") or 0.0)
        if veh_frac > self.max_veh_frac:
            self.max_veh_frac = veh_frac

        lc_veh = float(status.get("lowerCenterVehFrac") or 0.0)
        if lc_veh > self.max_lower_center_veh_frac:
            self.max_lower_center_veh_frac = lc_veh

        if _has_vehicle_detection(status):
            self.vehicle_det_samples += 1

        ctrl = _extract_controls(status)
        if abs(ctrl["rx"]) >= 0.25 or abs(ctrl["lx"]) >= 0.25 or abs(ctrl["ly"]) >= 0.25:
            self.camera_scan_samples += 1

        qte = str(status.get("s1QTE") or "none").lower()
        fsm = str(status.get("fsmOverride") or "").upper()
        qte_active = (qte != "none") or any(k in fsm for k in ("QTE", "LOCKPICK", "HOTWIRE", "KEY_CLONER"))
        if qte_active:
            self.qte_active_samples += 1

        if s1 == "in_vehicle":
            self.in_vehicle_samples += 1
            self.cur_in_vehicle_streak += 1
            if self.cur_in_vehicle_streak > self.max_in_vehicle_streak:
                self.max_in_vehicle_streak = self.cur_in_vehicle_streak
            if not qte_active:
                self.hotwire_cleared_samples += 1
                if motion > self.post_ignition_motion_max:
                    self.post_ignition_motion_max = motion
            if motion >= 1.5 and ctrl["r2"] >= 0.15:
                self.driving_motion_samples += 1
        else:
            self.cur_in_vehicle_streak = 0

        if s1 in ("map", "menu") or bool(status.get("needsVLMMenuAssist")):
            self.map_or_menu_samples += 1

        if bool(status.get("gpsDetected")) or bool(status.get("minimapHasDest")) or bool(status.get("hasMarkedSprayShop")):
            if s1 != "map" and s1 != "menu":
                self.gps_true_samples += 1
        elif bool(status.get("hasGpsAux")) and s1 == "in_vehicle":
            # Only count neural hasGpsAux when confirmed in_vehicle (never on full-screen map/menu!)
            self.gps_true_samples += 1

        if bool(status.get("hasRoad")):
            self.has_road_samples += 1

        expl = str(status.get("explanationZh") or "").lower()
        if (
            self.stage_id == "sell_car_menu"
            and (
                s1 == "menu"
                or bool(status.get("isPayNSpraySellMenu"))
                or bool(status.get("needsVLMMenuAssist"))
                or "sell" in expl
                or "賣車" in expl
                or "出售" in expl
            )
        ):
            self.sell_menu_samples += 1

        progress = str(status.get("intentProgress") or "").strip().lower()
        if progress in ("done", "completed"):
            self.completed_signal = True


class ZeroHallucinationStageVerifier:
    """嚴格零幻覺逐階段證據檢核器：
    每一階段必須同時滿足：
      1) 真實狀態證據 (valid status telemetry)
      2) 真實乾淨畫面證據 (verified JPEG file on disk from /api/frame.jpg)
      3) 階段專屬物理/位移/GPS/選單硬證據
    否則一律標記為 NOT_REACHED / IN_PROGRESS / FAIL，並詳列缺口。
    """

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.buckets: Dict[str, StageEvidenceBucket] = {
            s["id"]: StageEvidenceBucket(stage_id=s["id"], title_zh=s["title_zh"])
            for s in STAGES
        }
        self.transitions: List[Dict[str, Any]] = []
        self.regressions: List[Dict[str, Any]] = []
        self.post_map_gps_observed: bool = False
        self.s4_waypoint_confirmed: bool = False
        self.s5_in_vehicle_samples: int = 0
        self.s5_in_vehicle_streak: int = 0
        self.max_s5_in_vehicle_streak: int = 0
        self.s5_in_vehicle_gps_detected_samples: int = 0
        self.s5_in_vehicle_gps_detected_streak: int = 0
        self.max_s5_in_vehicle_gps_detected_streak: int = 0
        self.post_sell_returned_gameplay: bool = False
        self.saw_sell_menu: bool = False
        self.sell_cycle_baseline: Optional[int] = None
        self.sell_cycle_incremented: bool = False
        self.current_stage_id: Optional[str] = None
        self.non_6stage_counts: Dict[str, int] = {}

    def observe(self, ts: float, status: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
        raw_node = str(status.get("activeIntentNode") or "")
        raw_idx = status.get("activeIntentIndex")
        sid = canonical_stage_id(raw_node, int(raw_idx) if isinstance(raw_idx, int) else None)
        if sid not in self.buckets:
            self.non_6stage_counts[sid] = self.non_6stage_counts.get(sid, 0) + 1
            return sid, None

        transition_ev: Optional[Dict[str, Any]] = None
        if self.current_stage_id is not None and sid != self.current_stage_id:
            prev_idx = stage_index_of(self.current_stage_id)
            next_idx = stage_index_of(sid)
            direction = "forward" if next_idx > prev_idx else ("regression" if next_idx < prev_idx else "same")
            transition_ev = {
                "timestamp": utc_iso(ts),
                "ts": round(ts, 3),
                "fromStage": self.current_stage_id,
                "toStage": sid,
                "fromIndex": prev_idx,
                "toIndex": next_idx,
                "direction": direction,
                "s1State": str(status.get("s1State") or "unknown"),
                "motionEma": round(float(status.get("motionEma") or 0.0), 3),
                "hasGpsAux": bool(status.get("hasGpsAux", False)),
                "explanationZh": str(status.get("explanationZh") or ""),
            }
            self.transitions.append(transition_ev)
            prev_bucket = self.buckets[self.current_stage_id]
            if direction == "forward":
                prev_bucket.exited_to_next = True
                prev_bucket.exited_to_stage = sid
            elif direction == "regression":
                prev_bucket.regressed_out_count += 1
                self.regressions.append(transition_ev)

        self.current_stage_id = sid
        bucket = self.buckets[sid]
        bucket.record_sample(ts, status)

        # Cross-stage physical confirmation signals (strict zero-hallucination: NEVER trust hasGpsAux on map/menu!)
        s1_now = str(status.get("s1State") or "unknown").lower()
        gps_det_now = bool(status.get("gpsDetected")) or bool(status.get("minimapHasDest"))
        waypoint_ok_now = bool(status.get("waypointConfirmed")) or bool(status.get("hasMarkedSprayShop"))

        if sid in ("mark_paynspray_map", "drive_to_paynspray") and waypoint_ok_now:
            self.s4_waypoint_confirmed = True

        if sid == "drive_to_paynspray":
            if s1_now == "in_vehicle":
                self.s5_in_vehicle_samples += 1
                self.s5_in_vehicle_streak += 1
                if self.s5_in_vehicle_streak > self.max_s5_in_vehicle_streak:
                    self.max_s5_in_vehicle_streak = self.s5_in_vehicle_streak
                if gps_det_now or waypoint_ok_now:
                    self.s5_in_vehicle_gps_detected_samples += 1
                    self.s5_in_vehicle_gps_detected_streak += 1
                    if self.s5_in_vehicle_gps_detected_streak > self.max_s5_in_vehicle_gps_detected_streak:
                        self.max_s5_in_vehicle_gps_detected_streak = self.s5_in_vehicle_gps_detected_streak
                    if self.max_s5_in_vehicle_gps_detected_streak >= 2:
                        self.post_map_gps_observed = True
                else:
                    self.s5_in_vehicle_gps_detected_streak = 0
            else:
                self.s5_in_vehicle_streak = 0
                self.s5_in_vehicle_gps_detected_streak = 0
        if bucket.sell_menu_samples > 0:
            self.saw_sell_menu = True
        raw_cycle = status.get("cycleCount")
        if isinstance(raw_cycle, int):
            if sid == "sell_car_menu" and self.sell_cycle_baseline is None:
                self.sell_cycle_baseline = raw_cycle
            elif self.saw_sell_menu and self.sell_cycle_baseline is not None and raw_cycle > self.sell_cycle_baseline:
                self.sell_cycle_incremented = True
        if self.saw_sell_menu and str(status.get("s1State") or "").lower() == "on_foot":
            self.post_sell_returned_gameplay = True

        return sid, transition_ev

    def attach_frame(self, stage_id: str, rel_frame_path: str) -> None:
        if stage_id in self.buckets:
            self.buckets[stage_id].frame_paths.append(rel_frame_path)

    def _verified_frames(self, bucket: StageEvidenceBucket) -> List[str]:
        valid_paths: List[str] = []
        for rel in bucket.frame_paths:
            abs_p = (self.run_dir / rel) if not os.path.isabs(rel) else Path(rel)
            if is_valid_jpeg_file(abs_p):
                valid_paths.append(rel)
        return valid_paths

    def evaluate_all(self) -> Dict[str, Any]:
        stage_results: List[Dict[str, Any]] = []
        pass_count = 0

        for st in STAGES:
            sid = st["id"]
            b = self.buckets[sid]
            v_frames = self._verified_frames(b)
            missing: List[str] = []
            evidence: Dict[str, Any] = {
                "entered": b.entered,
                "validSamples": b.valid_samples,
                "totalSamples": b.total_samples,
                "verifiedFrameCount": len(v_frames),
                "sampleFrames": v_frames[:5],
                "s1Counts": b.s1_counts,
                "maxMotionEma": round(b.max_motion_ema, 3),
                "maxVehFrac": round(b.max_veh_frac, 4),
                "maxLowerCenterVehFrac": round(b.max_lower_center_veh_frac, 4),
                "vehicleDetSamples": b.vehicle_det_samples,
                "inVehicleSamples": b.in_vehicle_samples,
                "maxInVehicleStreak": b.max_in_vehicle_streak,
                "hotwireClearedSamples": b.hotwire_cleared_samples,
                "postIgnitionMotionMax": round(b.post_ignition_motion_max, 3),
                "mapOrMenuSamples": b.map_or_menu_samples,
                "gpsTrueSamples": b.gps_true_samples,
                "drivingMotionSamples": b.driving_motion_samples,
                "sellMenuSamples": b.sell_menu_samples,
                "exitedToNext": b.exited_to_next,
                "exitedToStage": b.exited_to_stage,
                "regressedOutCount": b.regressed_out_count,
            }

            if not b.entered or b.total_samples == 0:
                stage_results.append({
                    "stageIndex": st["index"] + 1,
                    "stageId": sid,
                    "titleZh": st["title_zh"],
                    "verdict": "NOT_REACHED",
                    "missingEvidence": ["尚未進入此階段（無遙測樣本）"],
                    "evidence": evidence,
                })
                continue

            # Pillar 1: real telemetry state
            if b.valid_samples < 1:
                missing.append("缺少有效模型狀態遙測 (validSamples < 1)")

            # Pillar 2: real clean JPEG frame on disk
            if len(v_frames) < 1:
                missing.append("缺少該階段乾淨原圖證據 (無已驗證 /api/frame.jpg)")

            # Pillar 3: stage-specific physical / displacement / GPS / menu hard evidence
            if sid == "find_car":
                has_veh = (b.vehicle_det_samples >= 1) or (b.max_veh_frac >= 0.04)
                has_scan_or_move = (b.max_motion_ema >= 0.35) or (b.camera_scan_samples >= 1)
                if not has_veh:
                    missing.append("未觀測到車輛視覺證據 (detections=0 且 vehFrac<0.04)")
                if not has_scan_or_move:
                    missing.append("無掃描或移動位移證據 (motionEma<0.35 且無搖桿掃描)")
                if not b.exited_to_next:
                    missing.append("尚未推進至下一階段 (approach_car / enter_and_hotwire)")

            elif sid == "approach_car":
                has_close_veh = (
                    b.max_veh_frac >= 0.08
                    or b.max_lower_center_veh_frac >= 0.05
                    or b.vehicle_det_samples >= 1
                )
                if not has_close_veh:
                    missing.append("缺少貼近車輛視覺證據 (vehFrac<0.08 且 lowerCenterVehFrac<0.05)")
                if b.max_motion_ema < 0.50:
                    missing.append(f"缺少貼近位移證據 (maxMotionEma={b.max_motion_ema:.2f} < 0.50)")
                if not b.exited_to_next:
                    missing.append("尚未推進至上車/勾鎖/點火階段")

            elif sid == "enter_and_hotwire":
                if b.max_in_vehicle_streak < 2:
                    missing.append(f"未達連續上車確認 (maxInVehicleStreak={b.max_in_vehicle_streak} < 2)")
                if b.hotwire_cleared_samples < 1:
                    missing.append("點火/勾鎖 QTE 未解除 (無非 QTE 車內樣本)")
                if not (b.post_ignition_motion_max >= 1.0 or (b.exited_to_next and b.hotwire_cleared_samples >= 2)):
                    missing.append(
                        f"缺少點火後位移或穩定完成證據 (postIgnitionMotionMax={b.post_ignition_motion_max:.2f})"
                    )
                if not b.exited_to_next:
                    missing.append("尚未推進至地圖標記/開車階段")

            elif sid == "mark_paynspray_map":
                if b.map_or_menu_samples < 1 and not self.s4_waypoint_confirmed:
                    missing.append("未觀測到開啟大地圖/選單證據 (mapOrMenuSamples=0)")
                if not b.exited_to_next:
                    missing.append("尚未離開地圖進入 drive_to_paynspray")
                if self.max_s5_in_vehicle_streak < 2:
                    missing.append(
                        f"尚未離開大地圖回到車內穩定駕駛 (maxS5InVehicleStreak={self.max_s5_in_vehicle_streak} < 2)"
                    )
                has_confirmed_gps_or_wp = (
                    self.max_s5_in_vehicle_gps_detected_streak >= 2
                    or (self.s4_waypoint_confirmed and self.max_s5_in_vehicle_streak >= 2)
                )
                if not has_confirmed_gps_or_wp:
                    missing.append(
                        "缺少進入 S5 (drive_to_paynspray) 車內連續 >=2 筆真實 GPS (gpsDetected=True) 或 waypointConfirmed/hasMarkedSprayShop=True 證據"
                        "（嚴禁以地圖逾時或 map 畫面雜訊 hasGpsAux 誤判 PASS）"
                    )

            elif sid == "drive_to_paynspray":
                if b.in_vehicle_samples < 5:
                    missing.append(f"車內駕駛樣本不足 (inVehicleSamples={b.in_vehicle_samples} < 5)")
                if b.driving_motion_samples < 3:
                    missing.append(
                        f"缺少持續動態行駛位移證據 (motion>=1.5 & R2>=0.15 僅 {b.driving_motion_samples} 筆 < 3)"
                    )
                if b.gps_true_samples < 1 and b.has_road_samples < 1:
                    missing.append("缺少 GPS 或車道感知證據 (hasGpsAux=0 且 hasRoad=0)")
                if not b.exited_to_next:
                    missing.append("尚未抵達噴漆店進入 sell_car_menu")

            elif sid == "sell_car_menu":
                if b.sell_menu_samples < 1:
                    missing.append("缺少噴漆店賣車選單真實證據 (sellMenuSamples=0)")
                has_physical_exit = self.post_sell_returned_gameplay or self.sell_cycle_incremented
                if not has_physical_exit:
                    missing.append(
                        "缺少賣車完成雙重實機確認 (需 cycleCount 遞增或賣後返回 on_foot，僅靠 intentProgress 不可單獨放行)"
                    )
                if not (b.completed_signal or self.sell_cycle_incremented or self.post_sell_returned_gameplay):
                    missing.append("缺少賣車完成訊號 (intentProgress 未見 done/completed)")

            if not missing:
                verdict = "PASS"
                pass_count += 1
            elif sid == self.current_stage_id and not b.exited_to_next:
                verdict = "IN_PROGRESS"
            else:
                verdict = "FAIL"

            stage_results.append({
                "stageIndex": st["index"] + 1,
                "stageId": sid,
                "titleZh": st["title_zh"],
                "verdict": verdict,
                "missingEvidence": missing,
                "evidence": evidence,
            })

        return {
            "passCount": pass_count,
            "totalStages": len(STAGES),
            "allStagesPassed": pass_count == len(STAGES),
            "regressionCount": len(self.regressions),
            "transitionCount": len(self.transitions),
            "non6StageNodeCounts": self.non_6stage_counts,
            "transitions": self.transitions,
            "regressions": self.regressions,
            "stages": stage_results,
        }


class StuckPointDetector:
    """5 類實機卡點偵測器：
    1) same_stage_stall       同階段停滯
    2) unignited_vehicle      未點火停滯
    3) lockpick_qte_stuck     勾鎖/複製遙控器卡死
    4) high_dynamic_wall_crash 高動態撞牆
    5) wrong_menu_entry       進錯選單
    """

    def __init__(self, cooldown_sec: float = 10.0) -> None:
        self.cooldown_sec = cooldown_sec
        self.last_fired_at: Dict[str, float] = {}
        self.stage_enter_ts: Dict[str, float] = {}
        self.cur_stage: Optional[str] = None
        self.unignited_since: Optional[float] = None
        self.qte_since: Optional[float] = None
        self.wrong_menu_since: Optional[float] = None
        self.recent_high_motion_ts: Optional[float] = None
        self.recent_high_motion_val: float = 0.0
        self.drive_low_motion_since: Optional[float] = None

    def _can_fire(self, kind: str, ts: float) -> bool:
        prev = self.last_fired_at.get(kind, -1e9)
        return (ts - prev) >= self.cooldown_sec

    def _mark_fired(self, kind: str, ts: float) -> None:
        self.last_fired_at[kind] = ts

    def check(self, ts: float, stage_id: str, status: Dict[str, Any]) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        if stage_id != self.cur_stage:
            self.cur_stage = stage_id
            self.stage_enter_ts[stage_id] = ts
            self.drive_low_motion_since = None

        enter_ts = self.stage_enter_ts.get(stage_id, ts)
        dwell_sec = ts - enter_ts

        s1 = str(status.get("s1State") or "unknown").lower()
        qte = str(status.get("s1QTE") or "none").lower()
        fsm = str(status.get("fsmOverride") or "").upper()
        motion = float(status.get("motionEma") or 0.0)
        stuck_prob = float(status.get("stuckProb") or 0.0)
        dep_l, dep_c, dep_r = _depth_lcr(status)
        ctrl = _extract_controls(status)
        v3_tel = status.get("v3Telemetry") or {}
        lb = status.get("ruleLoopBreaker") or {}

        # Track recent high-dynamic driving speed
        if s1 == "in_vehicle" and motion >= 4.0:
            self.recent_high_motion_ts = ts
            self.recent_high_motion_val = max(self.recent_high_motion_val, motion)
        elif self.recent_high_motion_ts is not None and (ts - self.recent_high_motion_ts) > 3.5:
            self.recent_high_motion_ts = None
            self.recent_high_motion_val = 0.0

        # 1) wrong_menu_entry: menu/map entered during non-menu gameplay stages
        is_gameplay_stage = stage_id in ("find_car", "approach_car", "enter_and_hotwire", "drive_to_paynspray")
        in_stray_menu = (
            is_gameplay_stage
            and (
                s1 in ("map", "menu")
                or bool(status.get("needsVLMMenuAssist"))
                or any(k in fsm for k in ("MENU", "PHOTO_MODE"))
            )
        )
        if in_stray_menu:
            if self.wrong_menu_since is None:
                self.wrong_menu_since = ts
            if (ts - self.wrong_menu_since) >= 2.0 and self._can_fire("wrong_menu_entry", ts):
                self._mark_fired("wrong_menu_entry", ts)
                gt_s1 = "map" if s1 == "map" else "menu"
                events.append({
                    "kind": "wrong_menu_entry",
                    "severity": "high",
                    "stageId": stage_id,
                    "summary": f"非選單階段 ({stage_id}) 誤入 {s1}/選單持續 {ts - self.wrong_menu_since:.1f}s",
                    "groundTruthS1": gt_s1,
                    "subLabel": f"wrong_menu_{gt_s1}",
                    "expectedAction": {"button": "circle", "lx": 0.0, "ly": 0.0, "r2": 0.0, "l2": 0.0},
                    "workaroundRule": "assist.no_minimap_menu_escape",
                    "correctionInstruction": "非選單/非搜尋階段誤入地圖或暫停選單，嚴禁 dpad_right，強制按 ○ (circle) 關閉選單返回遊戲",
                })
        else:
            self.wrong_menu_since = None

        # 2) unignited_vehicle: inside vehicle pressing throttle (or hotwire pending) with ~0 motion >= 7.5s
        unignited_cond = (
            s1 == "in_vehicle"
            and motion < 0.55
            and (
                ctrl["r2"] >= 0.35
                or qte == "lockpick_hotwire"
                or "HOTWIRE" in fsm
                or "IGNITION" in fsm
                or stage_id == "enter_and_hotwire"
            )
        )
        if unignited_cond:
            if self.unignited_since is None:
                self.unignited_since = ts
            if (ts - self.unignited_since) >= 7.5 and self._can_fire("unignited_vehicle", ts):
                self._mark_fired("unignited_vehicle", ts)
                events.append({
                    "kind": "unignited_vehicle",
                    "severity": "high",
                    "stageId": stage_id,
                    "summary": f"車內未點火/零位移持續 {ts - self.unignited_since:.1f}s (R2={ctrl['r2']:.2f}, motion={motion:.2f})",
                    "groundTruthS1": "in_vehicle",
                    "subLabel": "unignited_hotwire",
                    "expectedAction": {"button": "none", "lx": 0.0, "ly": 0.0, "r2": 0.0, "l2": 0.0},
                    "workaroundRule": "qte.lockpick_r_ignition",
                    "correctionInstruction": "載具尚未點火：停止無效踩 R2，改由 (R) 底部半圓 20°..160° 決定性點火 QTE 接管，期間屏蔽移動鍵與 △ 防誤下車",
                })
        else:
            self.unignited_since = None

        # 3) lockpick_qte_stuck: QTE active >= 10s without clearing
        qte_cond = (qte != "none") or any(k in fsm for k in ("QTE", "LOCKPICK", "KEY_CLONER"))
        if qte_cond:
            if self.qte_since is None:
                self.qte_since = ts
            if (ts - self.qte_since) >= 10.0 and self._can_fire("lockpick_qte_stuck", ts):
                self._mark_fired("lockpick_qte_stuck", ts)
                gt_s1 = "in_vehicle" if s1 == "in_vehicle" else "on_foot"
                events.append({
                    "kind": "lockpick_qte_stuck",
                    "severity": "high",
                    "stageId": stage_id,
                    "summary": f"勾鎖/複製遙控器 QTE ({qte}/{fsm}) 卡死 {ts - self.qte_since:.1f}s",
                    "groundTruthS1": gt_s1,
                    "subLabel": "lockpick_qte_stuck",
                    "expectedAction": {"button": "circle", "lx": 0.0, "ly": 0.0, "r2": 0.0, "l2": 0.0},
                    "workaroundRule": "qte.lockpick_abort_fuse",
                    "correctionInstruction": "勾鎖/複製遙控器 QTE 超過 10s 觸發熔斷：中止過期掃描、冷卻後重試或切換鄰近目標車（嚴禁按 □ 破窗）",
                })
        else:
            self.qte_since = None

        # 4) high_dynamic_wall_crash: sudden collapse from high speed with tight center clearance OR safety brake impact
        crash_from_speed = (
            self.recent_high_motion_ts is not None
            and s1 == "in_vehicle"
            and motion < 0.85
            and dep_c < 0.38
        )
        crash_brake_impact = (
            s1 == "in_vehicle"
            and bool(status.get("safetyBrakeActive"))
            and dep_c < 0.30
            and ctrl["r2"] >= 0.40
        )
        if (crash_from_speed or crash_brake_impact) and self._can_fire("high_dynamic_wall_crash", ts):
            self._mark_fired("high_dynamic_wall_crash", ts)
            steer_away = -0.65 if dep_l >= dep_r else 0.65
            events.append({
                "kind": "high_dynamic_wall_crash",
                "severity": "high",
                "stageId": stage_id,
                "summary": f"高動態撞牆／近景深度突降 (peakMotion={self.recent_high_motion_val:.2f}→{motion:.2f}, depC={dep_c:.2f})",
                "groundTruthS1": "in_vehicle",
                "subLabel": "high_dynamic_wall_crash",
                "expectedAction": {"button": "none", "lx": steer_away, "ly": 0.0, "r2": 0.0, "l2": 0.68},
                "workaroundRule": "assist.sem_depth_corridor_driver",
                "correctionInstruction": f"高動態過彎/逼近障礙前預減速：提前收 R2、輕煞 L2=0.68 並朝開闊側轉向 (LX={steer_away:+.2f})，維持鎖車尾禁 ○",
            })

        # 5) same_stage_stall: stage dwell exceeds threshold OR loop breaker / badInputStall fired
        st_cfg = STAGE_BY_ID.get(stage_id, {"stall_sec": 22.0})
        stall_limit = float(st_cfg.get("stall_sec", 22.0))
        if stage_id == "drive_to_paynspray":
            if motion < 0.75:
                if self.drive_low_motion_since is None:
                    self.drive_low_motion_since = ts
            else:
                self.drive_low_motion_since = None
            drive_stalled = self.drive_low_motion_since is not None and (ts - self.drive_low_motion_since) >= stall_limit
        else:
            drive_stalled = dwell_sec >= stall_limit

        upstream_stall = bool(v3_tel.get("badInputStall")) or bool(lb.get("active")) or stuck_prob >= 0.70
        if (drive_stalled or (upstream_stall and dwell_sec >= 8.0)) and self._can_fire("same_stage_stall", ts):
            self._mark_fired("same_stage_stall", ts)
            steer_open = -0.55 if dep_l >= dep_r else 0.55
            if stage_id in ("find_car", "approach_car"):
                exp_act = {"button": "none", "lx": steer_open, "ly": -0.85, "r2": 0.0, "l2": 0.0}
                corr = f"步行階段 ({stage_id}) 停滯 {dwell_sec:.1f}s：朝開闊側繞障移動並旋轉視角搜尋最近載具"
                gt_s1 = "on_foot"
            elif stage_id == "drive_to_paynspray":
                exp_act = {"button": "none", "lx": steer_open, "ly": 0.0, "r2": 0.0, "l2": 0.65}
                corr = f"開車赴噴漆店停滯 {dwell_sec:.1f}s：先倒車/脫困並朝開闊側轉向，保持單一思維鏈無 VLM 干擾"
                gt_s1 = "in_vehicle"
            elif stage_id == "mark_paynspray_map":
                exp_act = {"button": "circle", "lx": 0.0, "ly": 0.0, "r2": 0.0, "l2": 0.0}
                corr = f"設地圖點停滯 {dwell_sec:.1f}s：檢查是否停在探索清單，標記完噴漆店後按 ○ 離開地圖"
                gt_s1 = "map"
            elif stage_id == "sell_car_menu":
                exp_act = {"button": "cross", "lx": 0.0, "ly": 0.0, "r2": 0.0, "l2": 0.0}
                corr = f"賣車選單停滯 {dwell_sec:.1f}s：選取「出售載具」按 ✕ 確認，若拒收則按 ○ 退場換車"
                gt_s1 = "menu"
            else:
                exp_act = {"button": "triangle", "lx": 0.0, "ly": 0.0, "r2": 0.0, "l2": 0.0}
                corr = f"階段 {stage_id} 停滯 {dwell_sec:.1f}s：重新對齊車門長按 △ (1.1s) 或點火"
                gt_s1 = s1 if s1 != "unknown" else "on_foot"

            events.append({
                "kind": "same_stage_stall",
                "severity": "medium",
                "stageId": stage_id,
                "summary": f"同階段 ({stage_id}) 停滯 {dwell_sec:.1f}s (motion={motion:.2f}, stuckProb={stuck_prob:.2f})",
                "groundTruthS1": gt_s1,
                "subLabel": f"stall_{stage_id}",
                "expectedAction": exp_act,
                "workaroundRule": str(lb.get("lastBrokenRule") or f"v3_stall_{stage_id}"),
                "correctionInstruction": corr,
            })

        return events


def export_verified_hard_examples(
    run_dir: Path,
    hard_examples_dir: Path = DEFAULT_HARD_EXAMPLES_DIR,
) -> Dict[str, Any]:
    """Export verified stuck/correction events from a run dir into v3_hard_examples/labels.jsonl."""
    stuck_jsonl = run_dir / "stuck_events.jsonl"
    if not stuck_jsonl.is_file():
        return {"exported": 0, "skipped": 0, "rejected": 0, "labelsPath": str(hard_examples_dir / "labels.jsonl")}

    frames_dst = hard_examples_dir / "frames"
    labels_path = hard_examples_dir / "labels.jsonl"
    frames_dst.mkdir(parents=True, exist_ok=True)
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    existing_hashes = set()
    if labels_path.is_file():
        with labels_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if obj.get("auditEventHash"):
                        existing_hashes.add(str(obj["auditEventHash"]))
                    if obj.get("imagePath"):
                        existing_hashes.add(str(obj["imagePath"]))
                except Exception:
                    continue

    exported = 0
    skipped = 0
    rejected = 0
    exported_records: List[Dict[str, Any]] = []

    with stuck_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                rejected += 1
                continue

            if not ev.get("exportable", False):
                rejected += 1
                continue

            src_rel = str(ev.get("frameRelPath") or "")
            src_frame = run_dir / src_rel
            if not src_rel or not is_valid_jpeg_file(src_frame):
                rejected += 1
                continue

            ev_hash = str(ev.get("eventHash") or hashlib.sha1(f"{run_dir.name}:{src_rel}".encode()).hexdigest()[:16])
            dst_name = f"{run_dir.name}_{Path(src_rel).name}"
            dst_rel = f"frames/{dst_name}"
            if ev_hash in existing_hashes or dst_rel in existing_hashes:
                skipped += 1
                continue

            raw_rec = {
                "timestamp": ev.get("timestamp") or utc_iso(),
                "imagePath": dst_rel,
                "source": "v3_6stage_audit_verified",
                "verified": True,
                "auditEventHash": ev_hash,
                "auditRunId": run_dir.name,
                "stuckKind": ev.get("kind") or "unknown",
                "s1Predicted": ev.get("s1Predicted") or "unknown",
                "s1ProbsKey": ev.get("s1ProbsKey") or {},
                "groundTruthS1": ev.get("groundTruthS1") or "unknown",
                "subLabel": ev.get("subLabel") or ev.get("kind") or "audit_stuck",
                "minimapVisible": bool(ev.get("minimapVisible", True)),
                "expectedAction": ev.get("expectedAction") or {},
                "rawVlmAction": str(ev.get("rawVlmAction") or ""),
                "rawModelAction": ev.get("rawModelAction") or {},
                "workaroundRule": str(ev.get("workaroundRule") or "v3_audit_stuck"),
                "sampleWeight": float(ev.get("sampleWeight") or 6.0),
                "note": str(ev.get("correctionInstruction") or ev.get("summary") or ""),
                "modelVersion": str(ev.get("modelVersion") or "V3-EgoMemory-RoPE"),
                "activeIntentNode": str(ev.get("stageId") or ""),
            }
            clean_rec, err = sanitize_hard_example_record(raw_rec)
            if clean_rec is None or err is not None:
                rejected += 1
                continue

            shutil.copy2(src_frame, frames_dst / dst_name)
            with labels_path.open("a", encoding="utf-8") as out_fh:
                out_fh.write(json.dumps(clean_rec, ensure_ascii=False) + "\n")
            existing_hashes.add(ev_hash)
            existing_hashes.add(dst_rel)
            exported += 1
            exported_records.append(clean_rec)

    return {
        "exported": exported,
        "skipped": skipped,
        "rejected": rejected,
        "labelsPath": str(labels_path),
        "records": exported_records,
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    v = report["verification"]
    lines: List[str] = [
        f"# V3 6 階段實機零幻覺稽核報告 (`{report['runId']}`)",
        "",
        f"- **目標服務**: `{report['baseUrl']}`",
        f"- **模型版本**: `{report['modelVersion']}` (`isV3={report['isV3']}`)",
        f"- **稽核區間**: `{report['startedAt']}` → `{report['endedAt']}` ({report['durationSec']:.1f}s, {report['sampleCount']} 筆遙測, {report['capturedFrameCount']} 張乾淨原圖)",
        f"- **總體結論**: **{v['passCount']}/{v['totalStages']} 階段通過**（`allStagesPassed={v['allStagesPassed']}`）",
        f"- **意圖鏈倒退次數**: 觀測 `{v['regressionCount']}` 次 ｜ 上游回報 `stageRegressionCount={report['upstreamStageRegressionCount']}`",
        f"- **卡點偵測數**: `{report['stuckEventCount']}` 件",
        f"- **資料收集錄影**: `{report.get('recordingSummary', {}).get('runDir', '未啟用')}`",
        "",
        "## 零幻覺逐階段證據驗收表",
        "",
        "| 階段 | 名稱 | 判定 | 有效遙測 | 乾淨原圖 | 關鍵硬證據 | 缺失項目（未通過原因） |",
        "| :--- | :--- | :--- | ---: | ---: | :--- | :--- |",
    ]
    for st in v["stages"]:
        ev = st["evidence"]
        key_ev = (
            f"motionMax={ev['maxMotionEma']}, vehFrac={ev['maxVehFrac']}, "
            f"inVehStreak={ev['maxInVehicleStreak']}, gps={ev['gpsTrueSamples']}, "
            f"drvMove={ev['drivingMotionSamples']}, sellMenu={ev['sellMenuSamples']}"
        )
        miss = "；".join(st["missingEvidence"]) if st["missingEvidence"] else "—"
        lines.append(
            f"| S{st['stageIndex']} | `{st['stageId']}` ({st['titleZh']}) | **{st['verdict']}** | "
            f"{ev['validSamples']} | {ev['verifiedFrameCount']} | {key_ev} | {miss} |"
        )

    lines.extend(["", "## 卡點紀錄與修正指令", ""])
    stuck_list = report.get("stuckEvents") or []
    if not stuck_list:
        lines.append("- 本次實機觀察未觸發卡點警報。")
    else:
        for idx, se in enumerate(stuck_list, 1):
            lines.append(
                f"{idx}. **[{se['kind']}]** (`{se['stageId']}` @ {se['timestamp']})：{se['summary']}  \n"
                f"   - 原圖：`{se.get('frameRelPath', '-')}` ｜ 建議修正：`{se['correctionInstruction']}`  \n"
                f"   - `expectedAction`: `{json.dumps(se.get('expectedAction', {}), ensure_ascii=False)}`"
            )

    if report.get("hardExampleExport"):
        ex = report["hardExampleExport"]
        lines.extend([
            "",
            "## 下輪訓練資料匯出 (`--export-hard-examples`)",
            "",
            f"- 匯出成功：`{ex['exported']}` 筆 ｜ 重複略過：`{ex['skipped']}` 筆 ｜ 無效拒收：`{ex['rejected']}` 筆",
            f"- 目標檔案：`{ex['labelsPath']}`",
        ])

    return "\n".join(lines) + "\n"


def run_live_audit(args: argparse.Namespace) -> int:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.runs_dir) / run_id
    frames_dir = run_dir / "frames"
    stuck_dir = run_dir / "stuck_events"
    frames_dir.mkdir(parents=True, exist_ok=True)
    stuck_dir.mkdir(parents=True, exist_ok=True)

    client = LiveHTTPClient(args.base_url, timeout=2.5)
    verifier = ZeroHallucinationStageVerifier(run_dir)
    detector = StuckPointDetector(cooldown_sec=args.stuck_cooldown)

    telemetry_path = run_dir / "telemetry.jsonl"
    stuck_jsonl_path = run_dir / "stuck_events.jsonl"

    stop_requested = False

    def _on_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    if args.set_goal:
        code, resp = client.post_json("/api/v22/goal", {"goal": args.set_goal})
        print(f"[audit] POST /api/v22/goal -> HTTP {code} {resp.get('ok')}")

    recording_started = False
    recording_summary: Dict[str, Any] = {}
    if args.auto_record:
        code, resp = client.post_json("/api/v22/record/start", {})
        if code == 200 and resp.get("ok"):
            recording_started = True
            recording_summary = dict(resp)
            print(f"[audit] 自動開始資料收集錄影 -> {resp.get('runDir', '')}")
        else:
            print(f"[audit] ⚠️ 無法自動啟動錄影 (HTTP {code}): {resp.get('error', '')}")

    t_start = time.time()
    started_at_iso = utc_iso(t_start)
    poll_interval = 1.0 / max(0.2, float(args.poll_hz))
    last_frame_ts = 0.0
    last_app_status_ts = 0.0
    cached_app_gps: Dict[str, Any] = {"gpsDetected": False, "waypointConfirmed": False, "mapSearchRunning": False}
    sample_count = 0
    captured_frame_count = 0
    stuck_events_all: List[Dict[str, Any]] = []
    model_version = "unknown"
    is_v3 = False
    upstream_reg_count = 0

    try:
        with telemetry_path.open("a", encoding="utf-8") as tel_fh:
            while not stop_requested:
                now = time.time()
                if args.duration > 0 and (now - t_start) >= args.duration:
                    break

                code, status = client.get_json("/api/v22/status")
                if code != 200 or not isinstance(status, dict) or not status.get("ok"):
                    print(f"[audit] ⚠️ GET /api/v22/status 失敗 (HTTP {code}): {status.get('error', '')}")
                    time.sleep(min(1.0, poll_interval))
                    continue

                # Periodically fetch deterministic minimapHasDest & mapSearch.waypointConfirmed from /api/status
                if (now - last_app_status_ts) >= 1.5:
                    acode, app_st = client.get_json("/api/status")
                    if acode == 200 and isinstance(app_st, dict):
                        ms = app_st.get("mapSearch") or {}
                        ts1 = ((app_st.get("tree") or {}).get("s1") or {})
                        cached_app_gps = {
                            "gpsDetected": bool(ts1.get("minimapHasDest", False)),
                            "waypointConfirmed": bool(ms.get("waypointConfirmed", False)),
                            "mapSearchRunning": bool(ms.get("isRunning", False)),
                        }
                        last_app_status_ts = now
                if "gpsDetected" not in status:
                    status["gpsDetected"] = cached_app_gps["gpsDetected"]
                if "waypointConfirmed" not in status:
                    status["waypointConfirmed"] = cached_app_gps["waypointConfirmed"]
                if "mapSearchRunning" not in status:
                    status["mapSearchRunning"] = cached_app_gps["mapSearchRunning"]

                sample_count += 1
                model_version = str(status.get("modelVersion") or model_version)
                is_v3 = bool(status.get("isV3", is_v3))
                upstream_reg_count = max(upstream_reg_count, int(status.get("stageRegressionCount") or 0))

                stage_id, trans_ev = verifier.observe(now, status)
                if trans_ev is not None:
                    tag = "⚠️ 倒退" if trans_ev["direction"] == "regression" else "➡️ 推進"
                    print(
                        f"[audit] {tag}: {trans_ev['fromStage']} → {trans_ev['toStage']} "
                        f"(S1={trans_ev['s1State']}, motion={trans_ev['motionEma']}, gps={trans_ev['hasGpsAux']})"
                    )

                compact_sample = {
                    "ts": round(now, 3),
                    "timestamp": utc_iso(now),
                    "stageId": stage_id,
                    "activeIntentNode": status.get("activeIntentNode"),
                    "activeIntentIndex": status.get("activeIntentIndex"),
                    "intentProgress": status.get("intentProgress"),
                    "modelVersion": model_version,
                    "isV3": is_v3,
                    "s1State": status.get("s1State"),
                    "s1QTE": status.get("s1QTE"),
                    "fsmOverride": status.get("fsmOverride"),
                    "motionEma": status.get("motionEma"),
                    "vehFrac": status.get("vehFrac"),
                    "lowerCenterVehFrac": status.get("lowerCenterVehFrac"),
                    "hasRoad": status.get("hasRoad"),
                    "hasGpsAux": status.get("hasGpsAux"),
                    "gpsDetected": status.get("gpsDetected"),
                    "hasMarkedSprayShop": status.get("hasMarkedSprayShop"),
                    "waypointConfirmed": status.get("waypointConfirmed"),
                    "mapSearchRunning": status.get("mapSearchRunning"),
                    "depthClearanceLCR": status.get("depthClearanceLCR"),
                    "riskProbCal": status.get("riskProbCal"),
                    "stuckProb": status.get("stuckProb"),
                    "safetyBrakeActive": status.get("safetyBrakeActive"),
                    "needsVLMMenuAssist": status.get("needsVLMMenuAssist"),
                    "stageRegressionCount": status.get("stageRegressionCount", 0),
                    "controls": _extract_controls(status),
                    "explanationZh": status.get("explanationZh"),
                }
                tel_fh.write(json.dumps(compact_sample, ensure_ascii=False) + "\n")
                tel_fh.flush()

                # Periodic clean frame capture (or immediately on stage transition)
                want_frame = (now - last_frame_ts) >= args.frame_interval or (trans_ev is not None)
                if want_frame:
                    f_code, f_bytes = client.get_bytes("/api/frame.jpg")
                    if f_code == 200 and is_valid_jpeg_bytes(f_bytes):
                        fname = f"frame_{datetime.now().strftime('%H%M%S_%f')[:10]}_{stage_id}.jpg"
                        rel_p = f"frames/{fname}"
                        (frames_dir / fname).write_bytes(f_bytes)
                        verifier.attach_frame(stage_id, rel_p)
                        captured_frame_count += 1
                        last_frame_ts = now

                # Check 5 stuck-point detectors
                fired = detector.check(now, stage_id, status)
                for fev in fired:
                    idx = len(stuck_events_all) + 1
                    f_code, f_bytes = client.get_bytes("/api/frame.jpg")
                    frame_rel = ""
                    frame_ok = False
                    if f_code == 200 and is_valid_jpeg_bytes(f_bytes):
                        sname = f"stuck_{idx:03d}_{fev['kind']}_{stage_id}.jpg"
                        (stuck_dir / sname).write_bytes(f_bytes)
                        frame_rel = f"stuck_events/{sname}"
                        frame_ok = True
                        verifier.attach_frame(stage_id, frame_rel)
                        captured_frame_count += 1

                    ev_hash = hashlib.sha1(f"{run_id}:{idx}:{fev['kind']}:{stage_id}".encode()).hexdigest()[:16]
                    full_ev = {
                        **fev,
                        "eventIndex": idx,
                        "eventHash": ev_hash,
                        "timestamp": utc_iso(now),
                        "ts": round(now, 3),
                        "frameRelPath": frame_rel,
                        "frameVerified": frame_ok,
                        "exportable": frame_ok,
                        "verified": True,
                        "s1Predicted": str(status.get("s1State") or "unknown"),
                        "rawVlmAction": "",
                        "rawModelAction": {
                            **_extract_controls(status),
                            "fsmOverride": str(status.get("fsmOverride") or ""),
                        },
                        "minimapVisible": fev["groundTruthS1"] not in ("map", "menu", "loading", "cutscene"),
                        "modelVersion": model_version,
                        "sampleWeight": 6.0,
                        "telemetrySnapshot": compact_sample,
                    }
                    (stuck_dir / f"stuck_{idx:03d}_{fev['kind']}_{stage_id}.json").write_text(
                        json.dumps(full_ev, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    with stuck_jsonl_path.open("a", encoding="utf-8") as sfh:
                        sfh.write(json.dumps(full_ev, ensure_ascii=False) + "\n")
                    stuck_events_all.append(full_ev)
                    print(f"[audit] 🚨 卡點 #{idx} [{fev['kind']}] ({stage_id}): {fev['summary']} | 修正: {fev['correctionInstruction']}")

                elapsed_step = time.time() - now
                sleep_sec = max(0.05, poll_interval - elapsed_step)
                time.sleep(sleep_sec)
    finally:
        if recording_started:
            s_code, s_resp = client.post_json("/api/v22/record/stop", {})
            if s_code == 200:
                recording_summary = dict(s_resp)
                print(f"[audit] ⏹ 已停止資料收集錄影 ({s_resp.get('frameCount', 0)} 幀) -> {s_resp.get('runDir', '')}")

    t_end = time.time()
    verification = verifier.evaluate_all()
    export_res: Optional[Dict[str, Any]] = None
    if args.export_hard_examples:
        export_res = export_verified_hard_examples(run_dir, Path(args.hard_examples_dir))
        print(
            f"[audit] 📦 --export-hard-examples 完成: exported={export_res['exported']} "
            f"skipped={export_res['skipped']} rejected={export_res['rejected']}"
        )

    report = {
        "runId": run_id,
        "runDir": str(run_dir),
        "baseUrl": args.base_url,
        "startedAt": started_at_iso,
        "endedAt": utc_iso(t_end),
        "durationSec": round(t_end - t_start, 2),
        "sampleCount": sample_count,
        "capturedFrameCount": captured_frame_count,
        "modelVersion": model_version,
        "isV3": is_v3,
        "upstreamStageRegressionCount": upstream_reg_count,
        "stuckEventCount": len(stuck_events_all),
        "stuckEvents": stuck_events_all,
        "recordingSummary": recording_summary,
        "verification": verification,
        "hardExampleExport": export_res,
    }
    (run_dir / "audit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "audit_report.md").write_text(render_markdown_report(report), encoding="utf-8")
    print(
        f"[audit] ✅ 稽核報告已輸出: {run_dir / 'audit_report.md'} | "
        f"PASS {verification['passCount']}/{verification['totalStages']} | 倒退={verification['regressionCount']} | 卡點={len(stuck_events_all)}"
    )
    return 0


def run_self_test() -> int:
    """Deterministic unit self-test covering:
    1) Zero-hallucination verifier rejects missing frames / missing GPS / missing displacement.
    2) Full 6-stage run with real JPEG + real physical evidence marks all 6 PASS.
    3) Stage regression detection accurately counts backward transitions.
    4) All 5 stuck-point detectors fire with accurate correction instructions.
    5) --export-hard-examples exports verified samples with anti-poisoning guard & deduplication.
    """
    fake_jpeg = b"\xff\xd8\xff\xe0" + (b"\x00" * 1024) + b"\xff\xd9"

    with tempfile.TemporaryDirectory(prefix="v3_audit_selftest_") as tmp:
        tmp_path = Path(tmp)

        # --- Test 1: Strict zero-hallucination negative check (no frame, no GPS -> MUST NOT PASS!) ---
        run_neg = tmp_path / "run_neg"
        run_neg.mkdir()
        v_neg = ZeroHallucinationStageVerifier(run_neg)
        v_neg.observe(1.0, {"valid": True, "activeIntentNode": "find_car", "s1State": "on_foot", "motionEma": 0.1})
        v_neg.observe(2.0, {"valid": True, "activeIntentNode": "mark_paynspray_map", "s1State": "map", "hasGpsAux": False})
        v_neg.observe(3.0, {"valid": True, "activeIntentNode": "drive_to_paynspray", "s1State": "in_vehicle", "hasGpsAux": False})
        res_neg = v_neg.evaluate_all()
        assert res_neg["passCount"] == 0, f"Zero-hallucination MUST reject unproven stages, got {res_neg}"
        map_st = [s for s in res_neg["stages"] if s["stageId"] == "mark_paynspray_map"][0]
        assert map_st["verdict"] == "FAIL" and any("GPS" in m for m in map_st["missingEvidence"]), map_st

        # --- Test 2: Full 6-stage valid evidence + regression tracking ---
        run_pos = tmp_path / "run_pos"
        (run_pos / "frames").mkdir(parents=True)
        v_pos = ZeroHallucinationStageVerifier(run_pos)

        def save_frame(stage_id: str, idx: int) -> None:
            rel = f"frames/f_{idx}_{stage_id}.jpg"
            (run_pos / rel).write_bytes(fake_jpeg)
            v_pos.attach_frame(stage_id, rel)

        # Stage 1: find_car
        v_pos.observe(10.0, {"valid": True, "activeIntentNode": "find_car", "s1State": "on_foot", "motionEma": 0.6, "vehFrac": 0.06, "detections": [{"label": "car", "conf": 0.85}]})
        save_frame("find_car", 1)
        # Stage 2: approach_car
        v_pos.observe(12.0, {"valid": True, "activeIntentNode": "approach_car", "s1State": "on_foot", "motionEma": 0.9, "vehFrac": 0.14, "lowerCenterVehFrac": 0.08})
        save_frame("approach_car", 2)
        # Stage 3: enter_and_hotwire (QTE -> cleared + movement)
        v_pos.observe(14.0, {"valid": True, "activeIntentNode": "enter_and_hotwire", "s1State": "in_vehicle", "s1QTE": "lockpick_hotwire", "motionEma": 0.1})
        v_pos.observe(16.0, {"valid": True, "activeIntentNode": "enter_and_hotwire", "s1State": "in_vehicle", "s1QTE": "none", "motionEma": 1.4})
        save_frame("enter_and_hotwire", 3)
        # Stage 4: mark_paynspray_map (map -> waypointConfirmed / GPS acquired after returning in_vehicle)
        v_pos.observe(18.0, {"valid": True, "activeIntentNode": "mark_paynspray_map", "s1State": "map", "gpsDetected": False, "waypointConfirmed": False})
        v_pos.observe(20.0, {"valid": True, "activeIntentNode": "mark_paynspray_map", "s1State": "in_vehicle", "gpsDetected": True, "waypointConfirmed": True})
        save_frame("mark_paynspray_map", 4)
        # Stage 5: drive_to_paynspray (sustained driving + displacement + deterministic gpsDetected)
        for k in range(6):
            v_pos.observe(22.0 + k, {
                "valid": True, "activeIntentNode": "drive_to_paynspray", "s1State": "in_vehicle",
                "motionEma": 3.2, "gpsDetected": True, "hasGpsAux": True, "hasRoad": True,
                "actCont": {"r2": 180, "l2": 0, "lx": 0, "ly": 0},
            })
        save_frame("drive_to_paynspray", 5)
        # Simulate one regression (drive_to_paynspray -> find_car), then re-enter drive_to_paynspray and arrive at sell_car_menu
        v_pos.observe(29.0, {"valid": True, "activeIntentNode": "find_car", "s1State": "on_foot", "motionEma": 0.5})
        v_pos.observe(29.5, {
            "valid": True, "activeIntentNode": "drive_to_paynspray", "s1State": "in_vehicle",
            "motionEma": 2.4, "gpsDetected": True, "hasGpsAux": True, "hasRoad": True,
            "actCont": {"r2": 160, "l2": 0, "lx": 0, "ly": 0},
        })
        v_pos.observe(30.0, {"valid": True, "activeIntentNode": "sell_car_menu", "s1State": "menu", "needsVLMMenuAssist": True, "cycleCount": 0, "explanationZh": "噴漆店賣車出售載具"})
        v_pos.observe(32.0, {"valid": True, "activeIntentNode": "sell_car_menu", "s1State": "on_foot", "intentProgress": "done", "cycleCount": 1})
        save_frame("sell_car_menu", 6)

        res_pos = v_pos.evaluate_all()
        assert res_pos["allStagesPassed"] is True and res_pos["passCount"] == 6, f"Expected 6/6 PASS, got {res_pos}"
        assert res_pos["regressionCount"] == 1, f"Expected 1 regression, got {res_pos['regressionCount']}"

        # Regression test for 20261224_072737 live bug:
        # S4 stuck on map -> timeout to S5 still on map with noisy hasGpsAux=True & gpsDetected=False -> S4 MUST FAIL!
        run_s4_bug = tmp_path / "run_s4_bug"
        (run_s4_bug / "frames").mkdir(parents=True)
        v_s4 = ZeroHallucinationStageVerifier(run_s4_bug)
        (run_s4_bug / "frames" / "m1.jpg").write_bytes(fake_jpeg)
        v_s4.observe(50.0, {"valid": True, "activeIntentNode": "mark_paynspray_map", "s1State": "map", "hasGpsAux": False, "gpsDetected": False, "waypointConfirmed": False})
        v_s4.attach_frame("mark_paynspray_map", "frames/m1.jpg")
        # Timeout jumps to S5 while STILL stuck on map and noisy hasGpsAux=True
        v_s4.observe(96.0, {"valid": True, "activeIntentNode": "drive_to_paynspray", "s1State": "map", "hasGpsAux": True, "gpsDetected": False, "waypointConfirmed": False})
        s4_bug_res = [s for s in v_s4.evaluate_all()["stages"] if s["stageId"] == "mark_paynspray_map"][0]
        assert s4_bug_res["verdict"] == "FAIL", f"S4 timeout without real gpsDetected/waypointConfirmed MUST FAIL, got {s4_bug_res}"
        # Even if returned to in_vehicle in S5, without gpsDetected=True or waypointConfirmed=True, S4 MUST STILL FAIL!
        v_s4.observe(98.0, {"valid": True, "activeIntentNode": "drive_to_paynspray", "s1State": "in_vehicle", "hasGpsAux": True, "gpsDetected": False, "waypointConfirmed": False})
        s4_bug_res2 = [s for s in v_s4.evaluate_all()["stages"] if s["stageId"] == "mark_paynspray_map"][0]
        assert s4_bug_res2["verdict"] == "FAIL", f"S4 without gpsDetected=True or waypointConfirmed=True MUST FAIL, got {s4_bug_res2}"

        # Also verify Stage 6 rejects intentProgress="done" WITHOUT on_foot or cycleCount increment!
        run_s6_fake = tmp_path / "run_s6_fake"
        (run_s6_fake / "frames").mkdir(parents=True)
        v_s6 = ZeroHallucinationStageVerifier(run_s6_fake)
        v_s6.observe(40.0, {"valid": True, "activeIntentNode": "sell_car_menu", "s1State": "menu", "needsVLMMenuAssist": True, "intentProgress": "done", "cycleCount": 0})
        (run_s6_fake / "frames" / "s6.jpg").write_bytes(fake_jpeg)
        v_s6.attach_frame("sell_car_menu", "frames/s6.jpg")
        s6_res = [s for s in v_s6.evaluate_all()["stages"] if s["stageId"] == "sell_car_menu"][0]
        assert s6_res["verdict"] != "PASS", f"Stage 6 MUST require on_foot or cycleCount increment, got {s6_res}"

        # --- Test 3: All 5 Stuck Detectors ---
        det = StuckPointDetector(cooldown_sec=5.0)
        fired_kinds = set()
        # 3a. wrong_menu_entry
        det.check(100.0, "drive_to_paynspray", {"s1State": "map", "motionEma": 0.0})
        for e in det.check(103.0, "drive_to_paynspray", {"s1State": "map", "motionEma": 0.0}):
            fired_kinds.add(e["kind"])
            assert e["expectedAction"]["button"] == "circle"
        # 3b. unignited_vehicle
        det.check(110.0, "enter_and_hotwire", {"s1State": "in_vehicle", "motionEma": 0.1, "actCont": {"r2": 200}})
        for e in det.check(118.5, "enter_and_hotwire", {"s1State": "in_vehicle", "motionEma": 0.1, "actCont": {"r2": 200}}):
            fired_kinds.add(e["kind"])
        # 3c. lockpick_qte_stuck
        det.check(130.0, "enter_and_hotwire", {"s1State": "on_foot", "s1QTE": "lockpick_hotwire", "motionEma": 0.1})
        for e in det.check(141.0, "enter_and_hotwire", {"s1State": "on_foot", "s1QTE": "lockpick_hotwire", "motionEma": 0.1}):
            fired_kinds.add(e["kind"])
        # 3d. high_dynamic_wall_crash
        det.check(150.0, "drive_to_paynspray", {"s1State": "in_vehicle", "motionEma": 5.2, "depthClearanceLCR": [0.8, 0.8, 0.8]})
        for e in det.check(151.5, "drive_to_paynspray", {"s1State": "in_vehicle", "motionEma": 0.3, "depthClearanceLCR": [0.7, 0.22, 0.3]}):
            fired_kinds.add(e["kind"])
            assert e["expectedAction"]["l2"] > 0.5
        # 3e. same_stage_stall
        det.check(200.0, "find_car", {"s1State": "on_foot", "motionEma": 0.2})
        for e in det.check(225.0, "find_car", {"s1State": "on_foot", "motionEma": 0.2}):
            fired_kinds.add(e["kind"])

        expected_5 = {"wrong_menu_entry", "unignited_vehicle", "lockpick_qte_stuck", "high_dynamic_wall_crash", "same_stage_stall"}
        assert fired_kinds == expected_5, f"Missing stuck detectors: {expected_5 - fired_kinds}"

        # --- Test 4: --export-hard-examples + anti-poisoning guard + deduplication ---
        run_exp = tmp_path / "run_exp"
        (run_exp / "stuck_events").mkdir(parents=True)
        (run_exp / "stuck_events" / "stuck_001_wrong_menu.jpg").write_bytes(fake_jpeg)
        poison_attempt = {
            "kind": "wrong_menu_entry",
            "stageId": "drive_to_paynspray",
            "timestamp": utc_iso(),
            "frameRelPath": "stuck_events/stuck_001_wrong_menu.jpg",
            "exportable": True,
            "eventHash": "deadbeef01",
            "s1Predicted": "in_vehicle",
            "groundTruthS1": "map",
            "subLabel": "wrong_menu_map",
            "expectedAction": {"button": "dpad_right", "lx": 0.0, "ly": 0.0, "r2": 0.0, "l2": 0.0},
            "rawVlmAction": "dpad_right",
            "correctionInstruction": "誤入探索地圖，強制退出返回遊戲",
        }
        (run_exp / "stuck_events.jsonl").write_text(json.dumps(poison_attempt, ensure_ascii=False) + "\n", encoding="utf-8")
        he_dir = tmp_path / "hard_examples"
        ex1 = export_verified_hard_examples(run_exp, he_dir)
        assert ex1["exported"] == 1 and ex1["rejected"] == 0, ex1
        # Verify anti-poisoning guard flipped dpad_right -> circle!
        written = json.loads((he_dir / "labels.jsonl").read_text(encoding="utf-8").strip())
        assert written["expectedAction"]["button"] == "circle", f"Anti-poisoning failed: {written}"
        assert written["verified"] is True and written["rawVlmAction"] == "dpad_right"
        # Verify deduplication on second run
        ex2 = export_verified_hard_examples(run_exp, he_dir)
        assert ex2["exported"] == 0 and ex2["skipped"] == 1, ex2

    print("SELF_TEST_ALL_PASSED (zero-hallucination + 6-stage + regression + 5 stuck detectors + anti-poison export)")
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V3 6-Stage Live Audit & Zero-Hallucination Evidence Verifier")
    p.add_argument("--base-url", default="http://127.0.0.1:8766", help="PS5 AI Studio API base URL (default: http://127.0.0.1:8766)")
    p.add_argument("--duration", type=float, default=180.0, help="Observation duration in seconds (0 = until Ctrl+C)")
    p.add_argument("--poll-hz", type=float, default=2.0, help="GET /api/v22/status polling frequency in Hz (default: 2.0)")
    p.add_argument("--frame-interval", type=float, default=3.0, help="Seconds between periodic clean /api/frame.jpg captures")
    p.add_argument("--stuck-cooldown", type=float, default=10.0, help="Minimum seconds between same-kind stuck alerts")
    p.add_argument("--auto-record", dest="auto_record", action="store_true", default=True, help="Automatically POST /api/v22/record/start|stop (default: on)")
    p.add_argument("--no-auto-record", dest="auto_record", action="store_false", help="Disable automatic rollout recording")
    p.add_argument("--set-goal", default="", help="Optional goal to POST to /api/v22/goal before observing (e.g. steal_and_sell_car)")
    p.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="Directory to store audit runs")
    p.add_argument("--hard-examples-dir", default=str(DEFAULT_HARD_EXAMPLES_DIR), help="Directory for v3_hard_examples")
    p.add_argument("--export-hard-examples", action="store_true", help="Export verified stuck/correction samples to v3_hard_examples/labels.jsonl")
    p.add_argument("--export-from-run", default="", help="Offline mode: export verified hard examples from an existing run folder")
    p.add_argument("--self-test", action="store_true", help="Run built-in deterministic unit self-test suite")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.export_from_run:
        res = export_verified_hard_examples(Path(args.export_from_run), Path(args.hard_examples_dir))
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    return run_live_audit(args)


if __name__ == "__main__":
    sys.exit(main())
