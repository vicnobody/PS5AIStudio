#!/usr/bin/env python3
"""
PS5 AI Studio — Standalone Lightweight Web Gateway (Port 8767)
Decoupled OS process from PS5GeminiAgent:
- Polls 127.0.0.1:8766/api/status once per second in background, slicing heavy status -> fast GZip endpoints.
- Proxies /ws/h264 (native 60 FPS WebCodecs) & /api/stream.mjpg.
- Full responsive UI with:
  1. Live Goal -> Intent Action Chain + 6-Stage Pipeline Activation + Instant Intent-Switch Debug
  2. Vertical Top->Bottom Decision Tree with animated SVG Bézier flow wires & 3-box inspector
  3. Complete DualSense Remote Controller (all 20 buttons + 2 draggable 360° analog sticks)
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import time
from typing import Any, Dict, List, Optional

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

UPSTREAM = os.environ.get("PS5_UPSTREAM", "http://127.0.0.1:8766")
HOST = os.environ.get("PS5_GATEWAY_HOST", "0.0.0.0")
PORT = int(os.environ.get("PS5_GATEWAY_PORT", "8767"))
PROJECT_ROOT = Path(__file__).resolve().parent.parent
HARD_EXAMPLES_DIR = Path(
    os.environ.get(
        "PS5_V3_HARD_EXAMPLES_DIR",
        str(PROJECT_ROOT / "world_model" / "v3_hard_examples"),
    )
)
HARD_EXAMPLES_FRAMES_DIR = HARD_EXAMPLES_DIR / "frames"
HARD_EXAMPLES_LABELS_PATH = HARD_EXAMPLES_DIR / "labels.jsonl"
LEASE_JSON_PATH = Path(
    os.environ.get(
        "PS5_SANDBOX_LEASE_PATH",
        str(PROJECT_ROOT / "world_model" / "v3_live_audit" / "ps5_sandbox_lease.json"),
    )
)
SCOREBOARD_LIVE_PATH = Path(
    os.environ.get(
        "PS5_SCOREBOARD_LIVE_PATH",
        str(PROJECT_ROOT / "world_model" / "v3_live_audit" / "epoch_scoreboard_live.json"),
    )
)
SCOREBOARD_HISTORY_PATH = Path(
    os.environ.get(
        "PS5_SCOREBOARD_HISTORY_PATH",
        str(PROJECT_ROOT / "world_model" / "v3_live_audit" / "epoch_scoreboard_history.json"),
    )
)
SCOREBOARD_CHARTS_DIR = Path(
    os.environ.get(
        "PS5_SCOREBOARD_CHARTS_DIR",
        str(PROJECT_ROOT / "world_model" / "v3_live_audit" / "epoch_charts"),
    )
)
SHARP3D_DIR = Path(
    os.environ.get(
        "PS5_SHARP3D_DIR",
        "/Users/hsucw/.gemini/antigravity/brain/6b0aeb08-4a36-4285-88e0-d3e0de5a8b07/bev_v3_exp/flashocc_m4_run1/sharp_3d_models",
    )
)
SHARP3D_DIR.mkdir(parents=True, exist_ok=True)
SHARP3D_ALLOWED_EXTS = {".ply", ".html", ".png", ".json"}
SHARP3D_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
SHARP3D_MEDIA_TYPES = {
    ".ply": "application/octet-stream",
    ".html": "text/html; charset=utf-8",
    ".png": "image/png",
    ".json": "application/json; charset=utf-8",
}
SPRINT_DATASET_DIR = Path(
    os.environ.get(
        "PS5_SPRINT_DATASET_DIR",
        str(PROJECT_ROOT / "world_model" / "v3_live_audit" / "v40_sprint_dataset"),
    )
)
SPRINT_MANIFEST_PATH = SPRINT_DATASET_DIR / "sprint_dataset_manifest.json"
ALLOWED_SCOREBOARD_CLIP_BUCKETS = (
    "gold_sell_runs",
    "gold_survival_recoveries",
    "gold_corridor_and_nearmiss",
    "evidence_before_fix",
)
APP_BUNDLE_PATH = os.environ.get(
    "PS5_APP_BUNDLE_PATH",
    "/Users/hsucw/.gemini/antigravity/scratch/PS5AIStudio/dist/PS5 AI Studio.app",
)

app = FastAPI(title="PS5 AI Studio Gateway")
# Avoid burning Python CPU GZip-compressing frequent small 8KB JSON polls on LAN; keep GZip for large HTML/logs (>16KB).
app.add_middleware(GZipMiddleware, minimum_size=16384)

_client: Optional[httpx.AsyncClient] = None
_cache_lock = asyncio.Lock()
_launch_lock = asyncio.Lock()
_cached_raw: Dict[str, Any] = {}
_cached_ts: float = 0.0
_upstream_online: bool = False
_poller_task: Optional[asyncio.Task] = None


async def _ensure_upstream_app_running(timeout_sec: float = 10.0) -> tuple[bool, bool]:
    """Ensure PS5 AI Studio.app (port 8766) is running; auto-launches it hidden in background if closed.
    Returns (is_online, did_launch_now).
    """
    global _upstream_online, _cached_raw, _cached_ts
    assert _client is not None
    try:
        r = await _client.get(f"{UPSTREAM}/api/status", timeout=0.9)
        if r.status_code == 200:
            _upstream_online = True
            return True, False
    except Exception:
        pass

    async with _launch_lock:
        try:
            r = await _client.get(f"{UPSTREAM}/api/status", timeout=0.9)
            if r.status_code == 200:
                _upstream_online = True
                return True, False
        except Exception:
            pass

        if os.path.exists(APP_BUNDLE_PATH):
            try:
                subprocess.Popen(
                    ["open", "-g", "-j", APP_BUNDLE_PATH],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                return False, False

        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            await asyncio.sleep(0.30)
            try:
                r = await _client.get(f"{UPSTREAM}/api/status", timeout=0.9)
                if r.status_code == 200:
                    data = r.json()
                    async with _cache_lock:
                        _cached_raw = data
                        _cached_ts = time.time()
                    _upstream_online = True
                    return True, True
            except Exception:
                continue
        return False, False


def _build_lite(d: Dict[str, Any]) -> Dict[str, Any]:
    tree = d.get("tree") or {}
    s1 = tree.get("s1") or {}
    s4 = tree.get("s4") or {}
    s5 = tree.get("s5") or {}
    tc = d.get("tuningCurriculum") or {}
    ac = d.get("actionChain") or {}
    ms = d.get("mapSearch") or {}
    map_search_running = bool(ms.get("isRunning", False))
    vlm_tuning_active = bool(d.get("vlmTuningActive", False) or map_search_running)
    return {
        "ok": bool(d),
        "ts": round(_cached_ts, 2),
        "connected": bool(d.get("connected", False)),
        "connecting": bool(d.get("connecting", False)),
        "webLiveEnabled": bool(d.get("webLiveEnabled", True)),
        "aiRunning": bool(d.get("aiRunning", False)),
        "perceptionRunning": bool(d.get("perceptionRunning", False)),
        "vlmTuningActive": vlm_tuning_active,
        "mapSearchRunning": map_search_running,
        "mapSearchPhaseZh": str(ms.get("phaseZh") or ""),
        "liveControl": bool(d.get("liveControl", False)),
        "fsdHudEnabled": bool(d.get("fsdHudEnabled", False)),
        "enginePreset": d.get("enginePreset", ""),
        "enginePresetTag": d.get("enginePresetTag", ""),
        "depthCompositeFPS": d.get("depthCompositeFPS", 0),
        "videoFPS": d.get("videoFPS", 0),
        "videoRes": d.get("videoRes", "-"),
        "aiFPS": d.get("aiFPS", 0),
        "activeRoute": d.get("activeRoute", "-"),
        "branch": s4.get("activeBranchZh") or d.get("decisionSource") or "待命",
        "decisionSource": d.get("decisionSource", ""),
        "txSummary": d.get("txSummary", ""),
        "errorMessage": d.get("errorMessage", ""),
        "longTermGoal": d.get("longTermGoal", ""),
        "shortTermGoal": d.get("shortTermGoal", ""),
        "hp": s1.get("healthPct", -1),
        "hpBars": s1.get("healthBars", -1),
        "hpMaxBars": s1.get("healthMaxBars", 2),
        "stamina": s1.get("staminaPct", 100),
        "wanted": s1.get("wantedStars", 0),
        "level": tc.get("level", ""),
        "progressPct": tc.get("progressPct", 0),
        "elapsedSec": tc.get("elapsedSec", 0),
        "timeoutSec": tc.get("timeoutSec", 0),
        "curriculumStatus": tc.get("statusText", ""),
        "pad": {
            "keys": s5.get("keys") or [],
            "lx": s5.get("lx", 0),
            "ly": s5.get("ly", 0),
            "rx": s5.get("rx", 0),
            "ry": s5.get("ry", 0),
            "l2": s5.get("l2", 0),
            "r2": s5.get("r2", 0),
        },
        "actionChain": ac,
        "vision": s1.get("multiTileVision") or {},
        "intentTarget": d.get("intentTarget") or {},
    }


def _build_chain(d: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "actionChain": d.get("actionChain") or {},
        "intentTraceLogPath": d.get("intentTraceLogPath", ""),
        "recentIntentEvents": (d.get("recentIntentEvents") or [])[:30],
        "longTermGoal": d.get("longTermGoal", ""),
        "shortTermGoal": d.get("shortTermGoal", ""),
    }


def _build_v22_tree(d: Dict[str, Any], v22: Dict[str, Any]) -> Dict[str, Any]:
    bs = d.get("blockStats") or {}
    def bstat(*keys: str) -> tuple[float, int]:
        for key in keys:
            st = bs.get(key)
            if st:
                return (round(float(st.get("hz") or 0.0), 1), int(st.get("count") or 0))
        return (0.0, 0)

    vid_hz, vid_cnt = bstat("video")
    if vid_hz <= 0 and (d.get("videoFPS") or 0) > 0:
        vid_hz = float(d.get("videoFPS") or 0)
    vis_hz, vis_cnt = bstat("v3_vision", "v22_vision")
    s1_hz, s1_cnt = bstat("v3_s1", "v22_s1")
    s2_hz, s2_cnt = bstat("v3_s2", "v22_s2")
    wm_hz, wm_cnt = bstat("v3_wm", "v22_wm")
    fsm_hz, fsm_cnt = bstat("v3_fsm", "v22_fsm")
    qte_hz, qte_cnt = bstat("v3_qte", "v22_qte")
    brk_hz, brk_cnt = bstat("v3_brake", "v22_brake")
    vlm_hz, vlm_cnt = bstat("v3_vlm", "v22_vlm")
    drv_hz, drv_cnt = bstat("br_driving")
    foot_hz, foot_cnt = bstat("br_onfoot")
    hum_hz, hum_cnt = bstat("br_human")
    ls_hz, ls_cnt = bstat("out_lstick")
    rs_hz, rs_cnt = bstat("out_rstick")
    tr_hz, tr_cnt = bstat("out_triggers")
    bt_hz, bt_cnt = bstat("out_buttons")

    s1_state = str(v22.get("s1State") or "unknown")
    s1_zh = str(v22.get("s1StateZh") or "辨識中")
    fsm_ov = str(v22.get("fsmOverride") or "IDLE")
    vis_ms = round(float(v22.get("visionMs") or 0.0), 1)
    wm_ms = round(float(v22.get("wmMs") or 0.0), 1)
    act_c = v22.get("actCont") or {}
    keys_str = ", ".join(act_c.get("activeKeys") or []) or "無"
    goal = str(v22.get("goal") or "-")
    active_node = str(v22.get("activeIntentTitleZh") or v22.get("activeIntentNode") or "-")
    lcr = v22.get("depthClearanceLCR") or [0.85, 0.85, 0.85]
    lcr_txt = f"L{round(lcr[0]*100)}/C{round(lcr[1]*100)}/R{round(lcr[2]*100)}%"

    is_running = bool(v22.get("aiRunning")) or bool(v22.get("perceptionRunning")) or vis_hz > 0
    is_drv = s1_state == "in_vehicle" and is_running
    is_foot = (s1_state != "in_vehicle") and is_running
    is_qte = str(v22.get("s1QTE") or "none") != "none" or qte_hz > 0
    is_brk = bool(v22.get("safetyBrakeActive")) or brk_hz > 0
    is_vlm = bool(v22.get("needsVLMMenuAssist")) or vlm_hz > 0
    is_hum = bool(v22.get("humanTakeover")) or hum_hz > 0

    nodes: List[Dict[str, Any]] = [
        # Stage 1: Perception
        {
            "id": "v22_in", "code": "IN01", "stage": 1, "tint": "#22d3ee",
            "title": "🎥 H.264 串流",
            "active": vid_hz > 0, "hz": vid_hz, "count": vid_cnt,
            "status": f"{d.get('videoRes', '-')} • {'在線' if d.get('connected') else '離線'}",
            "inText": f"PS5 Remote Play 串流 ({d.get('videoRes', '-')})",
            "outText": f"硬體解碼 {vid_hz} FPS • 累計 {vid_cnt} 幀",
            "next": [{"to": "v22_vision", "cond": "BGR/NV12 畫面", "active": vis_hz > 0}],
        },
        {
            "id": "v22_vision", "code": "VN01", "stage": 1, "tint": "#a855f7",
            "title": "👁️ V3 Vision",
            "active": vis_hz > 0, "hz": vis_hz, "count": vis_cnt,
            "status": f"{vis_ms}ms ANE • {lcr_txt}",
            "inText": "288×512 RGB FP16 (CoreML ANE)",
            "outText": f"深度開闊 {lcr_txt} • 路心 {float(v22.get('roadCenterX') or 0):+.2f} • 偵測 {len(v22.get('detections') or [])} 件",
            "next": [
                {"to": "v22_s1", "cond": "13類狀態/QTE", "active": s1_hz > 0},
                {"to": "v22_wm", "cond": "z_wm 潛在特徵", "active": wm_hz > 0},
            ],
        },
        {
            "id": "v22_s1", "code": "S101", "stage": 1, "tint": "#38bdf8",
            "title": "🎯 S1 狀態辨識",
            "active": s1_hz > 0, "hz": s1_hz, "count": s1_cnt,
            "status": f"{s1_zh}",
            "inText": "Vision S1 13類 logits + 動作能量",
            "outText": f"主狀態: {s1_zh} ({s1_state})\n活躍: {', '.join(v22.get('s1ActiveStates') or []) or '無'}",
            "next": [
                {"to": "v22_s2", "cond": "更新意圖步進", "active": s2_hz > 0},
                {"to": "v22_qte", "cond": "QTE 觸發", "active": is_qte},
                {"to": "v22_vlm", "cond": "選單協助", "active": is_vlm},
            ],
        },
        # Stage 2: Intent & World Model
        {
            "id": "v22_s2", "code": "S201", "stage": 2, "tint": "#60a5fa",
            "title": "🧭 S2 意圖規劃",
            "active": s2_hz > 0, "hz": s2_hz, "count": s2_cnt,
            "status": active_node,
            "inText": f"目標: {goal}",
            "outText": f"當前節點: {active_node} ({v22.get('intentProgress', '-')})",
            "next": [{"to": "v22_wm", "cond": "Intent Embedding", "active": wm_hz > 0}],
        },
        {
            "id": "v22_wm", "code": "WM01", "stage": 2, "tint": "#818cf8",
            "title": "🧠 WorldModel V3",
            "active": wm_hz > 0, "hz": wm_hz, "count": wm_cnt,
            "status": f"{wm_ms}ms • 信心 {round(float(v22.get('actConf') or 0)*100)}%",
            "inText": "32-Frame RoPE 因果記憶環 + Intent Embedding (ANE)",
            "outText": f"ActConf={round(float(v22.get('actConf') or 0)*100)}% • Risk={round(float(v22.get('riskProbCal') or 0)*100)}% • OOD={round(float(v22.get('oodConf') or 0)*100)}%",
            "next": [{"to": "v22_fsm", "cond": "策略動作 + Traj5", "active": fsm_hz > 0}],
        },
        {
            "id": "v22_qte", "code": "QT01", "stage": 2, "tint": "#f472b6",
            "title": "⚡ QTE 反射",
            "active": is_qte, "hz": qte_hz, "count": qte_cnt,
            "status": str(v22.get("s1QTE") or "待機"),
            "inText": "Vision QTE-4 + DirectCV 粉紅/紅光偵測",
            "outText": f"QTE: {v22.get('s1QTE', 'none')} ({round(float(v22.get('qteConfidence') or 0)*100)}%)",
            "next": [{"to": "v22_fsm", "cond": "QTE 搶佔", "active": is_qte}],
        },
        {
            "id": "v22_vlm", "code": "VL01", "stage": 2, "tint": "#4ade80",
            "title": "📋 VLM 選單",
            "active": is_vlm, "hz": vlm_hz, "count": vlm_cnt,
            "status": "協助中" if is_vlm else "待機",
            "inText": "選單 / 地圖狀態觸發",
            "outText": f"需要 VLM 協助: {is_vlm}",
            "next": [{"to": "v22_fsm", "cond": "選單指令", "active": is_vlm}],
        },
        # Stage 3: Arbitration & Branches
        {
            "id": "v22_fsm", "code": "FS01", "stage": 3, "tint": "#f97316",
            "title": "🔀 S0 Hybrid FSM",
            "active": fsm_hz > 0, "hz": fsm_hz, "count": fsm_cnt,
            "status": fsm_ov,
            "inText": "WorldModel Policy + S1 + S2 + LoopBreaker",
            "outText": f"狀態: {fsm_ov}\n說明: {v22.get('explanationZh', '-')}",
            "next": [
                {"to": "v22_drv", "cond": "載具駕駛", "active": is_drv},
                {"to": "v22_foot", "cond": "步行探索", "active": is_foot},
                {"to": "v22_brake", "cond": "高風險急煞", "active": is_brk},
            ],
        },
        {
            "id": "v22_drv", "code": "BR01", "stage": 3, "tint": "#22c55e",
            "title": "🚗 駕車分支",
            "active": is_drv, "hz": drv_hz, "count": drv_cnt,
            "status": "駕駛中" if is_drv else "待機",
            "inText": "載具內狀態",
            "outText": f"R2={act_c.get('r2', 0)} L2={act_c.get('l2', 0)}",
            "next": [{"to": "v22_ls", "cond": "轉向", "active": is_drv}, {"to": "v22_tr", "cond": "油門煞車", "active": is_drv}],
        },
        {
            "id": "v22_foot", "code": "BR02", "stage": 3, "tint": "#2dd4bf",
            "title": "🚶 步行分支",
            "active": is_foot, "hz": foot_hz, "count": foot_cnt,
            "status": "執行中" if is_foot else "待機",
            "inText": "步行 / 找車狀態",
            "outText": f"節點: {active_node}",
            "next": [{"to": "v22_ls", "cond": "移動", "active": is_foot}, {"to": "v22_rs", "cond": "視角", "active": is_foot}],
        },
        {
            "id": "v22_brake", "code": "SF01", "stage": 3, "tint": "#ef4444",
            "title": "🚨 安全急煞",
            "active": is_brk, "hz": brk_hz, "count": brk_cnt,
            "status": "攔截中" if is_brk else "安全",
            "inText": f"Risk={round(float(v22.get('riskProbCal') or 0)*100)}% • Stuck={round(float(v22.get('stuckProb') or 0)*100)}%",
            "outText": f"安全煞車: {is_brk} • 破迴圈: {v22.get('ruleLoopBreakerCount', 0)}次",
            "next": [{"to": "v22_tr", "cond": "強制煞停", "active": is_brk}],
        },
        {
            "id": "v22_hum", "code": "P0", "stage": 3, "tint": "#fbbf24",
            "title": "🎮 人類接管",
            "active": is_hum, "hz": hum_hz, "count": hum_cnt,
            "status": "接管中" if is_hum else "待機",
            "inText": "實體 DualSense 最高優先",
            "outText": "人類操作直通 + DAgger 修正",
            "next": [{"to": "v22_ls", "cond": "直通", "active": is_hum}],
        },
        # Stage 4: DualSense 60Hz Outputs
        {
            "id": "v22_ls", "code": "KY01", "stage": 4, "tint": "#22d3ee",
            "title": "🕹️ 左搖桿 (L)",
            "active": ls_hz > 0, "hz": ls_hz, "count": ls_cnt,
            "status": f"X={round(float(act_c.get('lx') or 0)/32767, 2):+.2f} Y={round(float(act_c.get('ly') or 0)/32767, 2):+.2f}",
            "inText": "FSM / 手把左搖桿", "outText": f"累計 {ls_cnt} 次 ({ls_hz} FPS)", "next": [],
        },
        {
            "id": "v22_rs", "code": "KY02", "stage": 4, "tint": "#a855f7",
            "title": "🕹️ 右搖桿 (R)",
            "active": rs_hz > 0, "hz": rs_hz, "count": rs_cnt,
            "status": f"X={round(float(act_c.get('rx') or 0)/32767, 2):+.2f} Y={round(float(act_c.get('ry') or 0)/32767, 2):+.2f}",
            "inText": "視角控制", "outText": f"累計 {rs_cnt} 次 ({rs_hz} FPS)", "next": [],
        },
        {
            "id": "v22_tr", "code": "KY03", "stage": 4, "tint": "#22c55e",
            "title": "⚡ R2/L2 扳機",
            "active": tr_hz > 0, "hz": tr_hz, "count": tr_cnt,
            "status": f"R2={round(float(act_c.get('r2') or 0)/2.55)}% L2={round(float(act_c.get('l2') or 0)/2.55)}%",
            "inText": "油門與煞車", "outText": f"累計 {tr_cnt} 次 ({tr_hz} FPS)", "next": [],
        },
        {
            "id": "v22_bt", "code": "KY04", "stage": 4, "tint": "#facc15",
            "title": "🔘 功能按鍵",
            "active": bt_hz > 0, "hz": bt_hz, "count": bt_cnt,
            "status": keys_str,
            "inText": "10鍵策略與互動", "outText": f"按鍵: {keys_str} • 累計 {bt_cnt} 次", "next": [],
        },
    ]
    model_ver = str(v22.get("modelVersion") or "V3-EgoMemory-RoPE")
    return {
        "mode": "v22",
        "modelVersion": model_ver,
        "isV3": bool(v22.get("isV3", True)),
        "stageRegressionCount": int(v22.get("stageRegressionCount") or 0),
        "activeRoute": f"{model_ver} ({s1_zh} → {fsm_ov})",
        "v22Goal": goal,
        "v22IntentIndex": int(v22.get("activeIntentIndex") or 0),
        "v22IntentChain": v22.get("intentChain") or [],
        "v22Progress": str(v22.get("intentProgress") or "-"),
        "nodes": nodes,
    }


def _build_tree(d: Dict[str, Any]) -> Dict[str, Any]:
    bs = d.get("blockStats") or {}
    def _b(key: str) -> tuple[float, int]:
        st = bs.get(key) or {}
        return (round(float(st.get("hz") or 0.0), 1), int(st.get("count") or 0))
    tree = d.get("tree") or {}
    s1 = tree.get("s1") or {}
    s2 = tree.get("s2") or {}
    s3 = tree.get("s3") or {}
    s4 = tree.get("s4") or {}
    s5 = tree.get("s5") or {}
    br = s4.get("activeBranch") or ""
    vlm_status = str(s2.get("localVLMStatus") or "")
    vlm_on = bool(vlm_status) and ("已卸載" not in vlm_status) and ("停用" not in vlm_status)
    ai_on = bool(d.get("aiRunning", False)) and not bool(s4.get("humanTakeover"))
    qte_on = bool(s3.get("qteActive"))
    wd_on = bool(s3.get("watchdogActive"))
    driving_on = br == "driving"
    onfoot_on = br == "on_foot_cv"
    menu_on = br in ("menu_ocr", "cutscene_dialogue")
    reflex_on = br == "reflex_interrupt" or bool(s4.get("humanTakeover"))
    r2_on = bool(s5.get("r2GateEnabled", True))

    nodes: List[Dict[str, Any]] = [
        # Stage 1: Perception
        {
            "id": "in_video", "code": "IN01", "stage": 1, "tint": "#22d3ee",
            "title": "🎥 PS5 H.264 串流",
            "active": (s1.get("videoFps") or 0) > 0,
            "status": f"{s1.get('videoFps', 0)} FPS • {s1.get('videoRes', '-')}",
            "summary": f"主角={s1.get('charDetected', False)} • 碰撞={s1.get('collision', False)}",
            "inText": f"串流解析度: {s1.get('videoRes', '-')}\n連線狀態: {'已連線' if d.get('connected') else '未連線'}",
            "outText": f"幀率: {s1.get('videoFps', 0)} FPS\n主角偵測: {s1.get('charDetected', False)}",
            "next": [
                {"to": "ai_vlm", "cond": "關鍵幀送 VLM", "active": vlm_on and (s1.get("videoFps") or 0) > 0},
                {"to": "rt_jev", "cond": "即時特徵匯流", "active": ai_on and (s1.get("videoFps") or 0) > 0},
            ],
        },
        {
            "id": "cv_yolo", "code": "CV01", "stage": 1, "tint": "#fb923c",
            "title": f"🎯 {s1.get('yoloModelName') or 'YOLO26n'}-ANE 偵測",
            "active": bool(s1.get("yoloEnabled")) and (s1.get("yoloCount") or 0) > 0,
            "status": f"{s1.get('yoloCount', 0)} 物件 • {s1.get('yoloHz', 0)} Hz",
            "summary": f"小地圖={s1.get('minimapDest', '無')} • 提示={s1.get('hudPromptBtn', 'none')}",
            "inText": f"ANE 控頻: YOLO {s1.get('yoloHz', 0)} Hz",
            "outText": f"物件數: {s1.get('yoloCount', 0)}\n互動提示: {s1.get('hudPromptBtn', 'none')}",
            "next": [
                {"to": "rt_jev", "cond": "物件與提示特徵", "active": bool(s1.get("yoloEnabled")) and ai_on},
                {"to": "rt_qte", "cond": "E1 互動提示插隊", "active": qte_on},
            ],
        },
        {
            "id": "cv_depth", "code": "CV02", "stage": 1, "tint": "#38bdf8",
            "title": "🌊 DepthAnything 深度",
            "active": bool(s1.get("depthEnabled")) and (s1.get("depthHz") or 0) > 0,
            "status": f"L/C/R = {s1.get('depthL', '-')}/{s1.get('depthC', '-')}/{s1.get('depthR', '-')}",
            "summary": f"{s1.get('depthHz', 0)} Hz • {s1.get('depthMs', 0)}ms",
            "inText": f"ANE 深度推論: {s1.get('depthHz', 0)} Hz",
            "outText": f"左={s1.get('depthL', '-')}% 中={s1.get('depthC', '-')}% 右={s1.get('depthR', '-')}%",
            "next": [
                {"to": "rt_jev", "cond": "3D 通路開闊度", "active": bool(s1.get("depthEnabled")) and ai_on},
                {"to": "br_drive", "cond": "E2 緊急防撞", "active": driving_on and bool(s1.get("collision"))},
            ],
        },
        {
            "id": "cv_clip", "code": "CV05", "stage": 1, "tint": "#22d3ee",
            "title": "🔮 MobileCLIP-S0",
            "active": (s1.get("clipHz") or 0) > 0,
            "status": (
                f"{(s1.get('multiTileVision') or {}).get('latencyMs', 0)}ms ANE • {s1.get('clipHz', 0)}Hz • {'⚠️卡死' if (s1.get('multiTileVision') or {}).get('isSemanticStuck') else '正常'}"
                if (s1.get("clipHz") or 0) > 0 else "OFF（待機未呼叫）"
            ),
            "summary": (" · ".join(((s1.get("multiTileVision") or {}).get("topClipConcepts") or [])[:2]) or "5切片零樣本語意") if (s1.get("clipHz") or 0) > 0 else "待機（未呼叫）",
            "inText": "5 切片 (全域+4象限) + YOLO 候選物件裁切 (256×256)",
            "outText": (
                "Top3: " + (" · ".join((s1.get("multiTileVision") or {}).get("topClipConcepts") or []) or "-") + "\n"
                + "5切片: " + (", ".join((s1.get("multiTileVision") or {}).get("tileTopLabels") or []) or "-") + "\n"
                + "意圖鎖定: " + str((d.get("intentTarget") or {}).get("targetLabel") or "無")
            ),
            "next": [
                {"to": "rt_jev", "cond": "18類 GTA 零樣本語意", "active": (s1.get("clipHz") or 0) > 0 and ai_on},
                {"to": "rt_wd", "cond": "語意卡死偵測", "active": (s1.get("clipHz") or 0) > 0 and bool((s1.get("multiTileVision") or {}).get("isSemanticStuck"))},
                {"to": "br_drive", "cond": "意圖目標引導轉向", "active": (s1.get("clipHz") or 0) > 0 and bool((d.get("intentTarget") or {}).get("active"))},
            ],
        },
        {
            "id": "cv_vit", "code": "CV06", "stage": 1, "tint": "#34d399",
            "title": "🧠 FastViT-T8",
            "active": (s1.get("vitHz") or 0) > 0,
            "status": (
                f"{(s1.get('multiTileVision') or {}).get('vitLatencyMs', 0)}ms ANE • {s1.get('vitHz', 0)}Hz • {(s1.get('multiTileVision') or {}).get('vitGlobalLabel') or '-'}"
                if (s1.get("vitHz") or 0) > 0 else "OFF（待機未呼叫）"
            ),
            "summary": (
                f"{(s1.get('multiTileVision') or {}).get('vitGlobalLabel') or '-'} ({round(((s1.get('multiTileVision') or {}).get('vitGlobalConf') or 0)*100)}%)"
                + (
                    " • " + ", ".join(
                        str(o.get("yoloLabel", "")) + "→" + str(o.get("vitLabel", ""))
                        for o in ((s1.get("multiTileVision") or {}).get("objectTags") or [])[:2]
                    )
                    if ((s1.get("multiTileVision") or {}).get("objectTags"))
                    else ""
                )
            ) if (s1.get("vitHz") or 0) > 0 else "待機（未呼叫）",
            "inText": "共用 256×256 切片＋YOLO 物件裁切 -> FastViT-T8 F16",
            "outText": (
                f"全域: {(s1.get('multiTileVision') or {}).get('vitGlobalLabel') or '-'} ({round(((s1.get('multiTileVision') or {}).get('vitGlobalConf') or 0)*100)}%)\n"
                + "5切片: " + (", ".join((s1.get("multiTileVision") or {}).get("vitTileLabels") or []) or "-") + "\n"
                + "物件細分類: " + (
                    ", ".join(
                        f"{o.get('yoloLabel', '')}→{o.get('vitLabel', '')}({round((o.get('vitConf') or 0)*100)}%)"
                        for o in ((s1.get("multiTileVision") or {}).get("objectTags") or [])
                    )
                    or "無"
                )
            ),
            "next": [
                {"to": "rt_jev", "cond": "物件細分類特徵", "active": (s1.get("vitHz") or 0) > 0 and ai_on},
            ],
        },
        {
            "id": "cv_sem", "code": "CV07", "stage": 1, "tint": "#60a5fa",
            "title": "🌊 YOLO26-Sem ADE20K",
            "active": (s1.get("semSegHz") or 0) > 0,
            "status": (
                f"{(s1.get('semanticScene') or {}).get('latencyMs', 0)}ms ANE • {s1.get('semSegHz', 0)}Hz • {'🌊前方水域!' if (s1.get('semanticScene') or {}).get('waterAheadHazard') else '正常'}"
                if (s1.get("semSegHz") or 0) > 0 else "OFF（待機未呼叫）"
            ),
            "summary": ((s1.get("semanticScene") or {}).get("summaryZh") or "路面/天空/水面/海面") if (s1.get("semSegHz") or 0) > 0 else "待機（未呼叫）",
            "inText": "512×512 RGB -> YOLO26n-sem ADE20K (64×64 ANE, 5Hz)",
            "outText": (
                f"摘要: {(s1.get('semanticScene') or {}).get('summaryZh') or '-'}\n"
                f"路面: {(s1.get('semanticScene') or {}).get('roadPct', 0)}% | 人行道: {(s1.get('semanticScene') or {}).get('sidewalkPct', 0)}% | 天空: {(s1.get('semanticScene') or {}).get('skyPct', 0)}%\n"
                f"水域: {(s1.get('semanticScene') or {}).get('waterPct', 0)}% (海 {(s1.get('semanticScene') or {}).get('seaPct', 0)}%) | 前方水域警告: {'是 🌊' if (s1.get('semanticScene') or {}).get('waterAheadHazard') else '否'}"
            ),
            "next": [
                {"to": "rt_jev", "cond": "150類地形/水面語意", "active": (s1.get("semSegHz") or 0) > 0 and ai_on},
                {"to": "br_drive", "cond": "前方水域避險", "active": (s1.get("semSegHz") or 0) > 0 and bool((s1.get("semanticScene") or {}).get("waterAheadHazard"))},
            ],
        },
        {
            "id": "in_s0", "code": "S000", "stage": 1, "tint": "#4ade80",
            "title": "⚡ Swift S0 特徵",
            "active": bool(s1.get("s0Mode")),
            "status": f"模式={s1.get('s0Mode', '-')} ({s1.get('s0Conf', 0)}%)",
            "summary": f"抽取 {s1.get('s0ExtractUs', 0)}µs • {(s2.get('s0BodySummary') or '')[:70]}",
            "inText": "60Hz 零拷貝純像素光流特徵",
            "outText": f"判定: {s1.get('s0Mode', '-')} ({s1.get('s0Conf', 0)}%)\n3s 身體回報: {s2.get('s0BodySummary', '-')}",
            "next": [
                {"to": "rt_jev", "cond": "物理運動狀態", "active": bool(s1.get("s0Mode")) and ai_on},
                {"to": "rt_wd", "cond": "畫面停滯檢查", "active": wd_on},
            ],
        },
        {
            "id": "in_hud", "code": "IN02", "stage": 1, "tint": "#f43f5e",
            "title": "🔊 HUD / 聲學 / 通緝",
            "active": bool(s1.get("hudActive") or s1.get("audioActive") or s1.get("minimapHasDest") or (s1.get("wantedStars") or 0) > 0),
            "status": f"HP {s1.get('healthPct', -1)} • ★{s1.get('wantedStars', 0)} • {s1.get('audioSummary', '安靜')}",
            "summary": f"邊緣威脅={s1.get('edgeThreat', 'none')}",
            "inText": "HUD 血條/通緝星/熱度 + 48kHz 聲景",
            "outText": f"血量: {s1.get('healthPct', -1)}%\n通緝: ★{s1.get('wantedStars', 0)}\n聲學: {s1.get('audioSummary', '安靜')}",
            "next": [
                {"to": "ai_s2", "cond": "目標與通緝狀態", "active": ai_on},
                {"to": "rt_jev", "cond": "HUD/聲學語意", "active": ai_on},
            ],
        },
        # Stage 2: Strategy & Thinking
        {
            "id": "ai_vlm", "code": "CV04", "stage": 2, "tint": "#c084fc",
            "title": "🧠 本地 VLM 觀察",
            "active": vlm_on,
            "status": f"{vlm_status or '待命'} ({round(s2.get('localVLMMs') or 0)}ms)",
            "summary": (s2.get("localVLMObs") or "")[:95],
            "inText": "384px 純主畫面看圖描述（無目標污染）",
            "outText": f"場景錨點: {s2.get('localVLMSceneState', '-')}\n觀察: {s2.get('localVLMObs') or '尚無'}",
            "next": [
                {"to": "ai_s2", "cond": "場景語意更新", "active": vlm_on and ai_on},
                {"to": "rt_jev", "cond": "直通 Jev 路由", "active": vlm_on and ai_on},
            ],
        },
        {
            "id": "ai_s2", "code": "AI01", "stage": 2, "tint": "#3b82f6",
            "title": "🎯 S2 意圖與微目標",
            "active": bool(s2.get("committedMicroGoal") or s2.get("sys2Source") or d.get("activeAtomicIntent")),
            "status": f"{d.get('activeDomain', '-')} / {d.get('activeAtomicIntent', '-')}",
            "summary": f"FSM={s2.get('committedFSM', '-')} • {s2.get('committedMicroGoal') or s2.get('sys2Source') or '-'}",
            "inText": f"長期目標: {d.get('longTermGoal', '-')}\n短期目標: {d.get('shortTermGoal', '-')}",
            "outText": f"大類: {d.get('activeDomain', '-')}\n原子意圖: {d.get('activeAtomicIntent', '-')}\n微目標: {s2.get('committedMicroGoal') or '-'}",
            "next": [
                {"to": "rt_jev", "cond": "下發原子意圖與 FSM", "active": ai_on},
                {"to": "ai_s3", "cond": "Before/After 稽核", "active": bool(s2.get("cloudAllowed")) and (s2.get("cloudCalls") or 0) > 0},
            ],
        },
        {
            "id": "ai_s3", "code": "AI02", "stage": 2, "tint": "#a855f7",
            "title": "☁️ 雲端 S3 稽核反思",
            "active": bool(s2.get("cloudAllowed")) and (s2.get("cloudCalls") or 0) > 0,
            "status": f"呼叫 {s2.get('cloudCalls', 0)} 次",
            "summary": (s2.get("cloudHandling") or s2.get("cloudDiagnosis") or "未觸發")[:95],
            "inText": f"Before/After 對照: {s2.get('latestTransition') or '待收集'}",
            "outText": f"處置: {s2.get('cloudHandling') or '-'}\n診斷: {s2.get('cloudDiagnosis') or '-'}",
            "next": [
                {"to": "rt_jev", "cond": "非同步反思回授", "active": bool(s2.get("cloudAllowed")) and (s2.get("cloudCalls") or 0) > 0},
            ],
        },
        # Stage 3: Routing & Reflex
        {
            "id": "rt_jev", "code": "AI03", "stage": 3, "tint": "#60a5fa",
            "title": "🧭 Jev 情境路由 & S005 閘",
            "active": ai_on or True,
            "status": f"{s3.get('situationZh', '-')} • {s3.get('fastMs', 0)}ms",
            "summary": f"路由={s3.get('activeRoute', '-')} • 開車={s3.get('confirmedDriving', False)}",
            "inText": f"S005 覆寫: {d.get('invariantOverrideReason') or '無'}\n來源: {s2.get('committedSource') or '-'}",
            "outText": f"情境: {s3.get('situationZh', '-')}\n鎖定分支: {s4.get('activeBranchZh') or br or '-'}",
            "next": [
                {"to": "br_drive", "cond": "driving", "active": driving_on},
                {"to": "br_foot", "cond": "on_foot_cv", "active": onfoot_on},
                {"to": "br_menu", "cond": "menu/cutscene", "active": menu_on},
                {"to": "br_reflex", "cond": "reflex/human", "active": reflex_on},
            ],
        },
        {
            "id": "rt_qte", "code": "S003", "stage": 3, "tint": "#ef4444",
            "title": "⚡ P1 QTE 反射",
            "active": qte_on,
            "status": f"類型={s3.get('qteType', 'none')}",
            "summary": s3.get("qteStatus") or "待命",
            "inText": "60Hz 紅光勾鎖 / 方塊脈衝 / 螢幕提示偵測",
            "outText": f"狀態: {s3.get('qteStatus') or '未觸發'}",
            "next": [
                {"to": "br_reflex", "cond": "60Hz 獨佔搶佔", "active": qte_on},
            ],
        },
        {
            "id": "rt_wd", "code": "AI04", "stage": 3, "tint": "#f59e0b",
            "title": "🛡️ Watchdog 脫困",
            "active": wd_on,
            "status": f"卡住={s3.get('stuckSec', 0)}s",
            "summary": s3.get("watchdogMsg") or "正常",
            "inText": f"畫面停滯計時: {s3.get('stuckSec', 0)}s",
            "outText": f"動作: {s3.get('watchdogMsg') or '正常無需介入'}",
            "next": [
                {"to": "br_reflex", "cond": "脫困接管", "active": wd_on},
            ],
        },
        # Stage 4: Specialist Branch
        {
            "id": "br_drive", "code": "FM02", "stage": 4, "tint": "#f97316",
            "title": "🚗 開車專精",
            "active": driving_on,
            "status": "主控中" if driving_on else "待機",
            "summary": (s4.get("branchSummary") or "")[:95] if driving_on else "Depth 15Hz / YOLO 10Hz",
            "inText": "GPS 導航 + Depth 3D + Swift S0",
            "outText": (s4.get("branchSummary") or "待機") if driving_on else "待機",
            "next": [
                {"to": "out_gate", "cond": "油門/煞車審查", "active": driving_on and r2_on},
                {"to": "out_pad", "cond": "60Hz 控車輸出", "active": driving_on},
            ],
        },
        {
            "id": "br_foot", "code": "FM01", "stage": 4, "tint": "#22d3ee",
            "title": "🚶 步行與 CV 互動",
            "active": onfoot_on,
            "status": "主控中" if onfoot_on else "待機",
            "summary": (s4.get("branchSummary") or "")[:95] if onfoot_on else "Depth 5Hz / YOLO 8Hz • 禁 R2",
            "inText": "VLM 場景 + 原子意圖 + 目標方向",
            "outText": (s4.get("branchSummary") or "待機") if onfoot_on else "待機",
            "next": [
                {"to": "out_gate", "cond": "防誤射保護", "active": onfoot_on and r2_on},
                {"to": "out_pad", "cond": "步行與互動輸出", "active": onfoot_on},
            ],
        },
        {
            "id": "br_menu", "code": "FM04", "stage": 4, "tint": "#a855f7",
            "title": "📋 選單 / 過場",
            "active": menu_on,
            "status": s4.get("activeBranchZh", br) if menu_on else "待機",
            "summary": (s4.get("branchSummary") or "")[:95] if menu_on else "Depth/YOLO 0Hz • 防誤觸",
            "inText": "VLM / OCR 選單與地圖狀態",
            "outText": (s4.get("branchSummary") or "待機") if menu_on else "待機",
            "next": [
                {"to": "out_pad", "cond": "純按鍵導航", "active": menu_on},
            ],
        },
        {
            "id": "br_reflex", "code": "FM03", "stage": 4, "tint": "#ef4444",
            "title": "🚨 反射中斷 / 接管",
            "active": reflex_on,
            "status": "人類接管" if s4.get("humanTakeover") else ("插隊中" if br == "reflex_interrupt" else "待機"),
            "summary": (s4.get("branchSummary") or "")[:95] if reflex_on else "QTE / 看門狗 / 實體手把最高優先",
            "inText": "E0 手把直通 / E1 QTE / AI04 看門狗",
            "outText": (s4.get("branchSummary") or "待機") if reflex_on else "待機",
            "next": [
                {"to": "out_pad", "cond": "高優先直通輸出", "active": reflex_on},
            ],
        },
        # Stage 5: Safety Gate & Output
        {
            "id": "out_gate", "code": "KY02", "stage": 5, "tint": "#ef4444" if s5.get("r2Blocked") else "#22c55e",
            "title": "🔒 載具與誤射安全閘",
            "active": r2_on,
            "status": "已攔截 R2/L2" if s5.get("r2Blocked") else f"保護中 ({d.get('triggerGateProfile', '-')})",
            "summary": (s5.get("r2Reason") or "")[:95],
            "inText": f"安全設定檔: {d.get('triggerGateProfile', '-')}",
            "outText": f"狀態: {'已攔截 ' + str(s5.get('r2Reason') or '') if s5.get('r2Blocked') else '放行中'}",
            "next": [],
        },
        {
            "id": "out_pad", "code": "KY06", "stage": 5, "tint": "#2dd4bf",
            "title": "🎮 DualSense 60Hz 輸出",
            "active": True,
            "status": (s5.get("txSummary") or "-")[:60],
            "summary": (s5.get("decisionSource") or "")[:95],
            "inText": f"來源: {s5.get('decisionSource') or '-'}",
            "outText": f"TX: {s5.get('txSummary') or '-'}\n按鍵: {', '.join(s5.get('keys') or []) or '無'}",
            "next": [],
        },
    ]
    bmap = {
        "in_video": "video", "cv_yolo": "yolo", "cv_depth": "depth3d", "cv_clip": "clip", "cv_vit": "vit",
        "ai_vlm": "localVLM", "rt_jev": "localJev", "rt_qte": "qte", "rt_wd": "watchdog",
        "br_drive": "br_driving", "br_foot": "br_onfoot", "br_menu": "br_menu", "br_reflex": "br_reflex",
        "out_gate": "r2Gate", "out_pad": "arbiter",
    }
    for n in nodes:
        hz, cnt = _b(bmap.get(n["id"], ""))
        n["hz"] = hz
        n["count"] = cnt
    return {"mode": "v1", "activeRoute": d.get("activeRoute", "-"), "nodes": nodes}


def _build_tuning_lite(d: Dict[str, Any]) -> Dict[str, Any]:
    t = d.get("tuning") or {}
    hist = t.get("history") or []
    compact_hist = [
        {
            "timestamp": h.get("timestamp", ""),
            "level": h.get("curriculumLevel", ""),
            "status": h.get("status", ""),
            "timeSec": h.get("completionTimeSec", 0),
            "result": (h.get("resultSummary") or "")[:220],
            "proof": h.get("proofVideoFilename", ""),
        }
        for h in hist[:15]
    ]
    return {
        "level": t.get("currentCurriculumLevel", "L0a"),
        "goal": t.get("currentGoal", ""),
        "observation": t.get("currentObservation", ""),
        "proposedFix": t.get("currentProposedFix", ""),
        "timeoutSec": t.get("currentTimeoutSeconds", 20),
        "bestTimeByLevel": t.get("bestTimeByLevel") or {},
        "history": compact_hist,
    }


def _build_timeline_lite(d: Dict[str, Any]) -> Dict[str, Any]:
    tl = d.get("timeline") or []
    return {
        "items": [
            {
                "ts": item.get("ts", ""),
                "src": item.get("src", ""),
                "detail": (item.get("detail") or "")[:180],
            }
            for item in tl[:30]
        ]
    }


async def _poll_upstream_loop() -> None:
    global _cached_raw, _cached_ts, _upstream_online
    fail_streak = 0
    while True:
        try:
            assert _client is not None
            r = await _client.get(f"{UPSTREAM}/api/status", timeout=2.5)
            if r.status_code == 200:
                data = r.json()
                fail_streak = 0
                _upstream_online = True
                async with _cache_lock:
                    _cached_raw = data
                    _cached_ts = time.time()
            else:
                fail_streak += 1
        except Exception:
            fail_streak += 1
        if fail_streak >= 3:
            _upstream_online = False
            async with _cache_lock:
                _cached_raw = {
                    "connected": False,
                    "connecting": False,
                    "aiRunning": False,
                    "perceptionRunning": False,
                    "decisionSource": "💤 PS5 AI Studio App 未啟動（點「連線」自動背景喚醒）",
                }
                _cached_ts = time.time()
        await asyncio.sleep(0.8)


@app.on_event("startup")
async def _startup() -> None:
    global _client, _poller_task
    _client = httpx.AsyncClient(
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        timeout=httpx.Timeout(connect=3.0, read=None, write=5.0, pool=5.0),
    )
    _poller_task = asyncio.create_task(_poll_upstream_loop())


@app.on_event("shutdown")
async def _shutdown() -> None:
    if _poller_task:
        _poller_task.cancel()
    if _client:
        await _client.aclose()


@app.get("/api/lite")
async def api_lite() -> JSONResponse:
    async with _cache_lock:
        payload = _build_lite(_cached_raw)
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/chain")
async def api_chain() -> JSONResponse:
    async with _cache_lock:
        payload = _build_chain(_cached_raw)
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/tree")
async def api_tree() -> JSONResponse:
    async with _cache_lock:
        raw = dict(_cached_raw)
    if raw.get("enginePreset") == "local-world-model-v2" and _client is not None:
        try:
            r = await _client.get(f"{UPSTREAM}/api/v3/status", timeout=1.2)
            if r.status_code == 200:
                payload = _build_v22_tree(raw, r.json())
                return JSONResponse(payload, headers={"Cache-Control": "no-store"})
        except Exception:
            pass
    payload = _build_tree(raw)
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/tuning_lite")
async def api_tuning_lite() -> JSONResponse:
    async with _cache_lock:
        payload = _build_tuning_lite(_cached_raw)
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/timeline_lite")
async def api_timeline_lite() -> JSONResponse:
    async with _cache_lock:
        payload = _build_timeline_lite(_cached_raw)
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/compute_timeline")
async def api_compute_timeline(window: float = 10.0) -> Response:
    w = max(2.0, min(600.0, float(window)))
    res = await _cached_upstream_get(
        f"compute_timeline_{w:g}",
        f"/api/compute_timeline?window={w:g}",
        0.450,
        "application/json",
        timeout=4.0,
        empty_204=False,
    )
    if res.status_code == 502:
        return JSONResponse({"ok": False, "error": "upstream unreachable", "spans": [], "taskStats": []}, status_code=502)
    return res


@app.get("/api/fsd_hud")
async def api_fsd_hud() -> Response:
    assert _client is not None
    try:
        r = await _client.get(f"{UPSTREAM}/api/fsd_hud", timeout=1.5)
        return Response(
            content=r.content,
            status_code=r.status_code,
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )
    except Exception as exc:
        return JSONResponse({"enabled": False, "fsd": {"available": False}, "error": str(exc)}, status_code=502)


@app.get("/api/depth.mjpg")
async def proxy_depth_mjpg(request: Request) -> Response:
    assert _client is not None
    req = _client.build_request("GET", f"{UPSTREAM}/api/depth.mjpg")
    try:
        upstream_resp = await _client.send(req, stream=True)
    except Exception as exc:
        return Response(content=str(exc), status_code=502)

    if upstream_resp.status_code != 200:
        await upstream_resp.aclose()
        return Response(status_code=upstream_resp.status_code)

    async def gen():
        try:
            async for chunk in upstream_resp.aiter_bytes(chunk_size=4096):
                if await request.is_disconnected():
                    break
                if chunk:
                    yield chunk
        finally:
            await upstream_resp.aclose()

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


_proxy_cache: Dict[str, tuple[float, int, bytes]] = {}
_proxy_locks: Dict[str, asyncio.Lock] = {}


async def _cached_upstream_get(
    key: str,
    path: str,
    ttl_sec: float,
    media_type: str,
    timeout: float = 1.5,
    empty_204: bool = True,
) -> Response:
    assert _client is not None
    now = time.monotonic()
    hit = _proxy_cache.get(key)
    if hit is not None and (now - hit[0]) < ttl_sec:
        return Response(
            content=hit[2],
            status_code=hit[1],
            media_type=media_type,
            headers={"Cache-Control": "no-store"},
        )
    lock = _proxy_locks.setdefault(key, asyncio.Lock())
    async with lock:
        now2 = time.monotonic()
        hit2 = _proxy_cache.get(key)
        if hit2 is not None and (now2 - hit2[0]) < ttl_sec:
            return Response(
                content=hit2[2],
                status_code=hit2[1],
                media_type=media_type,
                headers={"Cache-Control": "no-store"},
            )
        try:
            r = await _client.get(f"{UPSTREAM}{path}", timeout=timeout)
            _proxy_cache[key] = (time.monotonic(), r.status_code, r.content)
            return Response(
                content=r.content,
                status_code=r.status_code,
                media_type=media_type,
                headers={"Cache-Control": "no-store"},
            )
        except Exception as exc:
            if empty_204:
                return Response(content=b"", status_code=204, media_type=media_type)
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.get("/api/depth.jpg")
async def api_depth_jpg() -> Response:
    return await _cached_upstream_get("depth_jpg", "/api/depth.jpg", 0.050, "image/jpeg", timeout=1.5, empty_204=True)


_fsm_script_cache: tuple[float, List[str]] = (0.0, [])


def _list_fsm_skill_scripts() -> List[str]:
    global _fsm_script_cache
    now = time.monotonic()
    if now - _fsm_script_cache[0] < 5.0 and _fsm_script_cache[1]:
        return _fsm_script_cache[1]
    fsm_dir = PROJECT_ROOT / "config" / "fsm"
    exclude = {"static_guards", "rule_toggles"}
    names: List[str] = []
    if fsm_dir.is_dir():
        for p in sorted(fsm_dir.glob("*.js")):
            if p.stem not in exclude:
                names.append(p.stem)
    _fsm_script_cache = (now, names)
    return names


_S1_LABELS_ZH = [
    "📋 選單", "🗺️ 地圖", "⏳ 載入", "🚗 載具內", "🚶 步行",
    "🌊 水中", "⭐ 通緝", "❤️ 低血量", "🚨 被捕",
    "🎬 過場", "🔫 戰鬥", "🏠 室內", "❓ 未知",
]
_SKILL_TITLES_ZH = {
    "main_loop": "🔄 main_loop (任務大迴圈)",
    "steal_and_sell_car": "💰 steal_and_sell_car (偷車賣車編排)",
    "steal_car": "🚗 steal_car (偷車組合技能)",
    "opt_a_toggle_shield": "🛣️ opt_a_toggle_shield (三合一走廊駕駛)",
    "opt_a_driving_shield": "🛡️ opt_a_driving_shield (獨立駕駛護盾)",
    "qte_lockpick": "🔓 qte_lockpick (R環開鎖/點火)",
    "k3_hotwire": "🔑 k3_hotwire (K3未點火救援)",
    "switch_seat": "💺 switch_seat (副駕換座 ▷)",
    "set_paynspray_waypoint": "🗺️ set_paynspray_waypoint (地圖噴漆店)",
    "sell_car_menu": "🏪 sell_car_menu (選單確認賣車)",
    "qte_mash_square": "⬜ qte_mash_square (方塊連按)",
    "qte_prompt_guard": "⚡ qte_prompt_guard (通用提示守衛)",
    "lock_and_approach_target": "🎯 lock_and_approach_target (PD鎖車接近)",
    "navigate_menu_atlas": "📋 navigate_menu_atlas (選單視覺圖鑑導航)",
}

_static_call_graph_cache: tuple[float, Dict[str, Any]] = (0.0, {})

_AGENT_ROLE_ZH = {
    "menu-atlas": "選單圖鑑擷取",
    "target-approach": "步行鎖車接近",
    "minimap-sync": "小地圖↔3D同步校準",
    "sysid-pack": "V4.0自動SysID數據採集",
    "live-sf-pilot": "60FPS實機任務試跑",
    "sf-optimizer": "SF狀態機熱更新",
    "verifier": "終端驗收稽核",
}


def _agent_purpose_zh(agent: str, raw_purpose: str) -> str:
    ag_low = (agent or "").lower()
    role = ""
    for prefix, zh in _AGENT_ROLE_ZH.items():
        if prefix in ag_low:
            role = zh
            break
    purp = (raw_purpose or "").strip()
    if not purp:
        return role or "PS5 沙盒實機任務"
    if role and role not in purp:
        short_p = (purp[:36] + "…") if len(purp) > 36 else purp
        return f"{role} ({short_p})"
    return (purp[:46] + "…") if len(purp) > 46 else purp


def _parse_any_epoch(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)):
        f = float(val)
        return f if f > 0 else None
    if isinstance(val, str) and val.strip():
        s = val.strip()
        try:
            f = float(s)
            return f if f > 0 else None
        except ValueError:
            pass
        try:
            iso = s[:-1] + "+00:00" if s.endswith("Z") else s
            return datetime.fromisoformat(iso).timestamp()
        except Exception:
            return None
    return None


def _read_ps5_lease_payload(
    raw_status: Optional[Dict[str, Any]] = None,
    v3: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    now = time.time()
    raw_s = raw_status or {}
    v3_s = v3 or {}
    ai_on = bool(v3_s.get("aiRunning", raw_s.get("aiRunning", False)))
    is_hum = bool(v3_s.get("humanTakeover", False))

    data: Dict[str, Any] = {}
    file_present = False
    if LEASE_JSON_PATH.is_file():
        try:
            txt = LEASE_JSON_PATH.read_text(encoding="utf-8")
            if txt.strip():
                parsed = json.loads(txt)
                if isinstance(parsed, dict):
                    data = parsed
                    file_present = True
        except Exception:
            pass

    active_raw = data.get("activeLease") or data.get("active_lease")
    active_out: Optional[Dict[str, Any]] = None
    cur_active_sec = 0.0
    if isinstance(active_raw, dict) and str(active_raw.get("agent") or "").strip():
        ag = str(active_raw.get("agent")).strip()
        purp = str(active_raw.get("purpose") or "")
        ttl = max(1.0, float(active_raw.get("ttlSec") or active_raw.get("ttl") or 120.0))
        acq_ep = _parse_any_epoch(active_raw.get("acquiredAtEpoch") or active_raw.get("acquiredAt"))
        exp_ep = _parse_any_epoch(active_raw.get("expiresAtEpoch") or active_raw.get("expiresAt"))
        if exp_ep is not None:
            rem_sec = max(0.0, exp_ep - now)
            expired = now > (exp_ep + 1.5)
        else:
            rem_sec = max(0.0, float(active_raw.get("remainingSec") or ttl))
            expired = False
        if acq_ep is not None:
            eff_end = min(now, exp_ep) if exp_ep is not None else now
            cur_active_sec = max(0.0, eff_end - acq_ep)
        if not expired:
            active_out = {
                "agent": ag,
                "purpose": purp,
                "purposeZh": _agent_purpose_zh(ag, purp),
                "ttlSec": round(ttl, 1),
                "remainingSec": round(rem_sec, 1),
                "elapsedSec": round(cur_active_sec, 1),
                "acquiredAt": active_raw.get("acquiredAt"),
                "expiresAt": active_raw.get("expiresAt"),
            }

    queue_out: List[Dict[str, Any]] = []
    for idx, q in enumerate(data.get("queue") or []):
        if isinstance(q, dict) and str(q.get("agent") or "").strip():
            q_ag = str(q.get("agent")).strip()
            q_purp = str(q.get("purpose") or "")
            enq_ep = _parse_any_epoch(q.get("enqueuedAtEpoch") or q.get("enqueuedAt"))
            w_sec = max(0.0, now - enq_ep) if enq_ep is not None else float(q.get("waitingSec") or 0.0)
            queue_out.append({
                "position": idx + 1,
                "agent": q_ag,
                "purpose": q_purp,
                "purposeZh": _agent_purpose_zh(q_ag, q_purp),
                "waitingSec": round(w_sec, 1),
            })
        elif isinstance(q, str) and q.strip():
            queue_out.append({
                "position": idx + 1,
                "agent": q.strip(),
                "purpose": "",
                "purposeZh": _agent_purpose_zh(q.strip(), ""),
                "waitingSec": 0.0,
            })

    boot_guard = data.get("bootGuard") if isinstance(data.get("bootGuard"), dict) else {}
    boot_active = bool(boot_guard.get("active", False))
    boot_hint = str(boot_guard.get("holderHint") or "live-sf-pilot (保護執行中)") if boot_active else ""

    stats_in = data.get("stats") if isinstance(data.get("stats"), dict) else {}
    history_in = [h for h in (data.get("history") or []) if isinstance(h, dict)]
    total_sessions = max(len(history_in), int(stats_in.get("totalSessions") or 0))
    completed_sec = float(stats_in.get("completedActiveSec") or 0.0)
    started_ep = _parse_any_epoch(data.get("brokerStartedAtEpoch") or data.get("brokerStartedAt"))
    if started_ep is not None and (now - started_ep) > 0.5 and ("completedActiveSec" in stats_in or active_out is not None):
        uptime_sec = max(0.001, now - started_ep)
        util_pct = min(100.0, max(0.0, ((completed_sec + cur_active_sec) / uptime_sec) * 100.0))
        total_active_sec = completed_sec + cur_active_sec
    else:
        uptime_sec = float(stats_in.get("brokerUptimeSec") or 0.0)
        total_active_sec = float(stats_in.get("totalActiveSec") or (completed_sec + cur_active_sec))
        util_pct = min(100.0, max(0.0, float(stats_in.get("sandboxUtilizationPct") or data.get("sandboxUtilizationPct") or 0.0)))

    if active_out is not None:
        status_state = "active_lease"
        holder_zh = f"🟢 操控中: {active_out['agent']} — {active_out['purposeZh']}, 剩餘 {int(round(active_out['remainingSec']))}s"
    elif boot_active:
        status_state = "boot_guard"
        holder_zh = f"🟢 操控中: {boot_hint}"
    elif is_hum:
        status_state = "human_takeover"
        holder_zh = "🎮 實體手把接管中（無外部 Agent 租約鎖）"
    elif ai_on:
        status_state = "unregistered_ai"
        holder_zh = "⚡ 本地 AI 執行中（沙盒佇列隨時可接棒）"
    else:
        status_state = "idle"
        holder_zh = "⚪ 沙盒空閒可租用（目前無 Agent 佔用 PS5）"

    if queue_out:
        queue_chain = " → ".join(x["agent"] for x in queue_out)
        queue_zh = f"⏳ 排隊中 ({len(queue_out)}): {queue_chain}"
    else:
        queue_zh = "⏳ 排隊中: 無等待佇列 (0)"

    last_hist = history_in[-1] if history_in else None
    last_handoff_zh = ""
    if isinstance(last_hist, dict) and last_hist.get("agent"):
        last_handoff_zh = f"上一棒: {last_hist.get('agent')} ({round(float(last_hist.get('durationSec') or 0))}s)"

    return {
        "ok": True,
        "ts": round(now, 3),
        "filePresent": file_present,
        "statusState": status_state,
        "holderDisplayZh": holder_zh,
        "queueDisplayZh": queue_zh,
        "lastHandoffZh": last_handoff_zh,
        "activeLease": active_out,
        "queue": queue_out,
        "history": history_in[-10:],
        "bootGuard": boot_guard,
        "stats": {
            "totalSessions": total_sessions,
            "totalActiveSec": round(total_active_sec, 2),
            "brokerUptimeSec": round(uptime_sec, 2),
            "sandboxUtilizationPct": round(util_pct, 1),
        },
    }


def _friendly_tag_zh(raw_tag: str) -> str:
    clean = (raw_tag or "").strip()
    if not clean or clean == "NONE" or "neural_passthrough" in clean:
        return "🧠 V3.3 神經直通"
    low = clean.lower()
    if "corridor_sf_drive" in low or "opt_a_drive_pass" in low:
        return "🛣️ 三合一走廊巡航"
    if "steal_getaway" in low:
        return "🚗 點火後穩定起步"
    if "ego_stuck_rev" in low:
        return "⏪ 受阻倒車脫困"
    if "side_keepout" in low:
        return "🚧 側向防擦撞修正"
    if "pullout_creep" in low:
        return "🚗 起步緩行切出"
    if "ood_caution" in low:
        return "⚠️ 陌生場景降速"
    if "k3_engine_off" in low or "hotwire" in low or "mash_circle" in low:
        return "🔑 K3 接線點火"
    if "lockpick_hold_peak" in low:
        return "🎯 R環紅點鎖定推桿"
    if "lockpick" in low:
        return "🔓 掃描 R環開鎖"
    if "switch_seat" in low:
        return "💺 副駕換回駕駛座"
    if "set_paynspray_waypoint_wait" in low:
        return "🗺️ 地圖動畫穩定等待"
    if "set_paynspray_waypoint" in low or "menu_atlas" in low:
        return "🗺️ 噴漆店選單導航"
    if "sell_menu" in low:
        return "💰 噴漆店賣車確認"
    if "hold_tri" in low or "door_prompt" in low:
        return "🚗 長按△開門上車"
    if "break_window" in low or "mash_square" in low:
        return "⬜ 連按□破窗/互動"
    if "wake_cam" in low:
        return "🎥 喚醒視角掃描"
    if "lock_dock_at_door" in low:
        return "🚪 已精準停靠車門"
    if "lock_sidestep" in low:
        return "🚧 步行繞開障礙柱"
    if "lock_approach_flank" in low:
        return "🎯 PD視覺伺服貼近車門"
    if "lock_acquire_target" in low:
        return "🔍 走廊掃視鎖定目標車"
    if "sysid_pack" in low:
        return "🧪 V4.0 SysID 物理激發採集"
    if "scan_for_car" in low or "approach" in low or "target" in low:
        return "🎯 步行鎖車接近"
    return "🧩 " + clean.replace("pos:", "")


def _build_v3_meaning_summary(v3: Dict[str, Any], raw_status: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    raw_s = raw_status or {}
    ai_on = bool(v3.get("aiRunning", raw_s.get("aiRunning", False)))
    is_hum = bool(v3.get("humanTakeover", False))
    s1_state = str(v3.get("s1State") or "unknown")
    s1_zh = str(v3.get("s1StateZh") or "❓ 辨識中")
    ego_spd = float(v3.get("egoSpeed") or 0.0)
    motion_ema = float(v3.get("motionEma") or 0.0)
    flow_mag = float(v3.get("flowMagMean") or 0.0)
    act_c = v3.get("actCont") or {}
    min_fsm = v3.get("minimalFSM") or {}
    last_act = min_fsm.get("lastAction") or {}

    r2_norm = max(float(act_c.get("r2") or 0.0) / 255.0, float(last_act.get("r2") or 0.0))
    l2_norm = max(float(act_c.get("l2") or 0.0) / 255.0, float(last_act.get("l2") or 0.0))
    lx_norm = float(act_c.get("lx") or 0.0) / 32767.0 if act_c.get("lx") else float(last_act.get("lx") or 0.0)
    ly_norm = float(act_c.get("ly") or 0.0) / 32767.0 if act_c.get("ly") else float(last_act.get("ly") or 0.0)
    rx_norm = float(act_c.get("rx") or 0.0) / 32767.0 if act_c.get("rx") else float(last_act.get("rx") or 0.0)
    ry_norm = float(act_c.get("ry") or 0.0) / 32767.0 if act_c.get("ry") else float(last_act.get("ry") or 0.0)
    btns = list(dict.fromkeys([*(act_c.get("activeKeys") or []), *(last_act.get("buttons") or [])]))

    # 1. Honest Calibrated Speed
    if s1_state in ("map", "menu", "loading", "cutscene"):
        cal_spd = 0.0
        spd_idle = True
        spd_badge = f"⏸️ 介面靜止 (raw {ego_spd:.2f})"
    elif (motion_ema < 0.35 and r2_norm < 0.05 and flow_mag < 0.015) or (ego_spd < 0.23 and motion_ema < 0.22 and r2_norm < 0.05):
        cal_spd = 0.0
        spd_idle = True
        spd_badge = f"🛑 靜止怠速 (raw {ego_spd:.2f})"
    elif s1_state == "on_foot":
        cal_spd = max(0.06, min(1.0, max(ego_spd - 0.08, motion_ema * 0.26)))
        spd_idle = False
        spd_badge = f"🚶 步行移動 {cal_spd:.2f}"
    elif l2_norm > 0.32 and r2_norm < 0.08:
        cal_spd = max(0.06, min(1.0, max(0.0, ego_spd - 0.08)))
        spd_idle = False
        spd_badge = f"⏪ 煞車/倒車 (raw {ego_spd:.2f})"
    else:
        cal_spd = max(0.04, min(1.0, (ego_spd - 0.11) / 0.89))
        spd_idle = False
        pref = "🚗 慢行起步" if cal_spd < 0.22 else "🏎️ 行駛中"
        spd_badge = f"{pref} {cal_spd:.2f} (raw {ego_spd:.2f})"

    # 2. Dual-Color GPS & Minimap-3D Road-Center Sync
    mn = v3.get("minimapNav") or {}
    mm_conf = float(v3.get("minimapGpsConf") or 0.0)
    mm_steer = float(v3.get("minimapNavSteer") or 0.0)
    route_col = str(mn.get("gpsRouteColor") or "").lower()
    is_cyan = ("cyan" in route_col) or ("blue" in route_col)
    has_mm = bool(mn.get("gpsRouteDetected")) or mm_conf >= 0.25 or abs(mm_steer) > 0.015
    has_aux = bool(v3.get("gpsDetected") or v3.get("hasGpsAux"))
    has_any_gps = has_mm or has_aux
    if bool(mn.get("gpsRouteDetected")):
        nav_steer = float(mn.get("correctedNavSteer") or mm_steer)
    elif has_mm:
        nav_steer = mm_steer
    elif has_aux:
        nav_steer = float(v3.get("navSteerAux") or 0.0)
    else:
        nav_steer = 0.0
    nav_steer = max(-1.0, min(1.0, nav_steer))

    if has_mm and is_cyan:
        gps_badge = f"🔵青線GPS {nav_steer:+.2f}"
    elif has_mm:
        gps_badge = f"🟣紫線GPS {nav_steer:+.2f}"
    elif has_aux:
        gps_badge = f"🧭導航GPS {nav_steer:+.2f}"
    else:
        gps_badge = "⚪無GPS"

    has_road = bool(v3.get("hasRoad"))
    road_frac = float(v3.get("roadFrac") or 0.0)
    rcx = float(v3.get("roadCenterX") or 0.0)
    lcr = v3.get("depthClearanceLCR") or [0.85, 0.85, 0.85]
    depth9_arr = v3.get("corridorDepth9") or []
    road9_arr = v3.get("corridorRoad9") or []
    sync_score = 0.0
    if not has_any_gps:
        sync_delta = 0.0
        sync_state = "no_gps"
        sync_pill = "⚪ 無導航"
    elif not has_road and road_frac < 0.05:
        sync_delta = abs(nav_steer)
        sync_state = "no_3d_road"
        sync_pill = "🟠 3D無路 (依小地圖)"
    else:
        import math as _m
        corr_x = (-0.88, -0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66, 0.88)
        has_r9 = len(road9_arr) == 9
        has_d9 = len(depth9_arr) == 9
        rcx_c = max(-1.0, min(1.0, rcx))
        dr_w = []
        for i, xi in enumerate(corr_x):
            rv = max(0.0, min(1.0, float(road9_arr[i] or 0.0))) if has_r9 else 0.65 * _m.exp(-((xi - rcx_c) ** 2) / (2.0 * 0.45 * 0.45))
            dv_raw = max(0.0, min(1.0, float(depth9_arr[i] or 0.0))) if has_d9 else 0.75
            dv = 0.0 if dv_raw < 0.30 else dv_raw
            dr_w.append(dv * rv)
        w_tot = sum(dr_w)
        x_3d = (sum(corr_x[i] * dr_w[i] for i in range(9)) / w_tot) if w_tot > 1e-5 else rcx_c
        sync_delta = abs(nav_steer - x_3d)
        nk_w = 0.0
        nf_sum = 0.0
        for i, xi in enumerate(corr_x):
            kw = _m.exp(-((xi - nav_steer) ** 2) / (2.0 * 0.28 * 0.28))
            nk_w += kw
            nf_sum += kw * dr_w[i]
        corr_feas = max(0.0, min(1.0, ((nf_sum / nk_w) if nk_w > 1e-6 else 0.0) / 0.42))
        heading_agree = max(0.0, min(1.0, 1.0 - sync_delta / 1.10))
        cam_align = 1.0
        if mn.get("arrowDetected"):
            raw_a = abs(float(mn.get("arrowHeadingDeg") or 0.0)) % 360.0
            abs_arrow = (360.0 - raw_a) if raw_a > 180.0 else raw_a
            if abs_arrow > 30.0:
                cam_align = max(0.0, min(1.0, _m.cos(_m.radians(min(90.0, abs_arrow)))))
        sync_score = max(0.0, min(1.0, cam_align * (0.55 * heading_agree + 0.45 * corr_feas)))
        center_open = ((dr_w[3] + dr_w[4] + dr_w[5]) / 3.0) >= 0.24
        sc_pct = int(round(sync_score * 100))
        if sync_score >= 0.68:
            sync_state = "aligned"
            sync_pill = f"🟢 同步一致 ({sc_pct}%·Δ{sync_delta:.2f})"
        elif sync_score >= 0.35 and abs(nav_steer) >= 0.28 and center_open:
            sync_state = "pre_turn"
            sync_pill = f"🟡 路口預轉彎 ({sc_pct}%·等3D缺口)"
        else:
            sync_state = "desync"
            sync_pill = f"🔴 鏡頭/高架失步 ({sc_pct}%·3D主控)"

    # 3. Live cv.match Visual Feature Hit Summary
    lm = min_fsm.get("lastMatch") or {}
    cm_score = max(0.0, min(1.0, float(lm.get("score") or 0.0)))
    cm_has = cm_score > 0.001
    cm_matched = bool(lm.get("matched", cm_score >= 0.65))
    cm_ncc = float(lm.get("patchNCC") or 0.0)
    cm_ms = float(lm.get("computeMs") or 0.0)
    cm_pct = int(round(cm_score * 100))
    cm_summary = (
        f"👁️ 視覺特徵匹配: score {cm_pct}% (NCC {cm_ncc:.2f}, 耗時 {cm_ms:.2f}ms)"
        if cm_has
        else "👁️ 視覺特徵匹配 (cv.match): 待命（0% OCR 純 CPU 特徵引擎就緒）"
    )

    # 4. 1-2 Line Traditional Chinese Causal Decision Explanation ("Why This Action Now?")
    fsm_active = bool(min_fsm.get("active", False))
    emerg_stop = bool(min_fsm.get("emergencyStop", False))
    stop_reason = str(min_fsm.get("stopReason") or "")
    last_tag = str(min_fsm.get("lastTag") or "")
    entry_skill = str(min_fsm.get("entrySkill") or "main_loop")
    stack = [str(x) for x in (min_fsm.get("activeCallStack") or []) if str(x)]
    leaf = stack[-1] if stack else (entry_skill if fsm_active else "")
    gf = min_fsm.get("guardFlags") or {}
    masked_inputs = [str(x) for x in (gf.get("lastMaskedInputs") or []) if str(x)]
    k6_stage = str(gf.get("actionMaskStage") or "")
    k6_blocked = int(gf.get("actionMaskBlockedCount") or 0)
    k3_hotwire = bool(gf.get("k3NeedsHotwire"))
    k6_suffix = f"（🛡️ K6 已攔截雜訊鍵: {', '.join(masked_inputs)}）" if masked_inputs else ""

    depth9 = v3.get("corridorDepth9") or []
    c_clr_pct = int(round((float(depth9[4]) if len(depth9) == 9 else float(lcr[1])) * 100))
    if not has_road:
        road_desc = "無明顯道路語意"
    elif abs(rcx) <= 0.08:
        road_desc = f"路心居中 ({rcx:+.2f})"
    elif rcx > 0:
        road_desc = f"路心{'偏右' if rcx > 0.24 else '微右'} ({rcx:+.2f})"
    else:
        road_desc = f"路心{'偏左' if rcx < -0.24 else '微左'} ({rcx:+.2f})"

    chain_str = " ➔ ".join(stack) if stack else (entry_skill or "main_loop")
    subline_zh = f"呼叫鏈: {chain_str} · 狀態: {_friendly_tag_zh(last_tag)}" + (
        f" · 🛡️ K6[{k6_stage}] 攔截 {k6_blocked}" if k6_stage and k6_stage != "none" else ""
    )

    low_tag = last_tag.lower()
    low_leaf = leaf.lower()
    dets = [d for d in (v3.get("detections") or []) if isinstance(d, dict) and not d.get("isEgo")]
    ext_veh = next((d for d in dets if d.get("classIndex") == 0 or str(d.get("label") or "").lower() == "vehicle"), None)

    if emerg_stop:
        cat_zh = "🛑 護欄急停"
        headline_zh = f"🛑 Slot 1 安全護欄強制急停（{stop_reason or '安全守衛觸發'}）→ 已切斷全部搖桿與油門輸出"
    elif is_hum:
        cat_zh = "🎮 手把接管"
        headline_zh = f"🎮 P0 實體手把接管中：玩家手動操控最高優先 → AI 暫停輸出（{s1_zh} · {spd_badge}）"
    elif not ai_on and not fsm_active:
        cat_zh = "⚪ 待命觀測"
        headline_zh = f"⚪ AI 待命中：目前畫面「{s1_zh}」· {spd_badge} · 前方淨空 {c_clr_pct}% · {gps_badge}"
        subline_zh = f"點擊「▶ 開始 AI」由 {entry_skill or 'main_loop'} 自動啟動閉迴路任務"
    elif "lockpick" in low_leaf or "lockpick" in low_tag or str(v3.get("s1QTE") or "") == "lockpick_hotwire":
        cat_zh = "🔑 點火/開鎖 QTE"
        sc_txt = f"score={cm_score:.2f}" if cm_has else f"信心 {round(float(v3.get('qteConfidence') or 0)*100)}%"
        headline_zh = f"🔑 車內點火 QTE：掃描 (R) 圓環紅區甜蜜點 ({sc_txt}) → 右搖桿推向峰值 ({rx_norm:+.2f}, {ry_norm:+.2f}){k6_suffix}"
    elif k3_hotwire or "hotwire" in low_leaf or "hotwire" in low_tag or "k3_engine_off" in low_tag or k6_stage == "qte_mash_circle":
        cat_zh = "🔑 K3 接線點火"
        headline_zh = f"🔑 K3 未點火救援：偵測踩油門車速仍為 0（引擎未發動）→ 自動連按 ○ / R 搖桿脈衝接線點火{k6_suffix}"
    elif "switch_seat" in low_leaf or "switch_seat" in low_tag or k6_stage == "switch_seat":
        cat_zh = "💺 副駕換座"
        m_txt = f" ({cm_pct}%)" if cm_has else ""
        headline_zh = f"💺 副駕自動換座：右下角視覺特徵比對「換座位 ▷」{m_txt} → 點按 ▶ 方向鍵切回駕駛座{k6_suffix}"
    elif "paynspray" in low_leaf or "menu" in low_leaf or "paynspray" in low_tag or "sell_menu" in low_tag or k6_stage in ("map_waypoint", "sell_car_menu") or s1_state in ("map", "menu"):
        is_sell = ("sell" in low_leaf) or ("sell_menu" in low_tag) or (k6_stage == "sell_car_menu")
        cat_zh = "💰 噴漆店賣車" if is_sell else "🗺️ 閉迴路地圖導航"
        m_note = f"選單視覺匹配 ({cm_pct}%)" if cm_has else ("全螢幕地圖已開啟" if s1_state == "map" else "選單畫面辨識中")
        b_note = f"點按 {', '.join(btns)}" if btns else ("等待 0.65s 選單動畫穩定" if "wait" in low_tag else "點選「🚗 載具 → 給點顏色噴漆店」")
        headline_zh = f"{'💰 噴漆店賣車選單' if is_sell else '🗺️ 閉迴路地圖導航'}：{m_note} → {b_note}{k6_suffix}"
    elif s1_state == "on_foot" or "steal_car" in low_leaf or "approach" in low_leaf or k6_stage == "on_foot":
        if ext_veh:
            cx_v = float(ext_veh.get("cx") or 0.5)
            area_pct = max(1, int(round(float(ext_veh.get("w") or 0.1) * float(ext_veh.get("h") or 0.1) * 100)))
            cat_zh = "🎯 步行鎖車"
            headline_zh = f"🎯 步行鎖車接近：偵測前方車輛 (cx={cx_v:.2f}, 佔比 {area_pct}%) → 對準車門前進 (LX={round(lx_norm*100):+d}%, LY={round(ly_norm*100):+d}%){k6_suffix}"
        else:
            cat_zh = "🚶 步行尋車"
            headline_zh = f"🚶 步行尋車掃描：前方淨空 {c_clr_pct}% × {road_desc} → 沿道路走廊推進搜尋目標車輛{k6_suffix}"
    elif bool(v3.get("safetyBrakeActive")) or "stuck_rev" in low_tag or (l2_norm > 0.25 and r2_norm < 0.08):
        cat_zh = "🚨 防撞/倒車脫困"
        headline_zh = f"🚨 走廊防撞脫困：前方淨空 {c_clr_pct}% × 風險 {round(float(v3.get('riskProbCal') or 0)*100)}% → 煞車/倒車 L2={round(l2_norm*100)}%、方向盤 LX={round(lx_norm*100):+d}%{k6_suffix}"
    else:
        cat_zh = "🚗 三合一走廊巡航"
        gps_part = gps_badge if has_any_gps else "沿路自由巡航"
        headline_zh = f"🚗 三合一走廊巡航：前方淨空 {c_clr_pct}% × {road_desc} × {gps_part} → 方向盤 LX={round(lx_norm*100):+d}%、油門 R2={round(r2_norm*100)}%{k6_suffix}"

    return {
        "calibratedSpeed": {
            "calibrated01": round(cal_spd, 3),
            "rawEgoSpeed": round(ego_spd, 4),
            "shortBadgeZh": spd_badge,
            "isIdle": spd_idle,
        },
        "gpsAndSync": {
            "hasAnyGps": has_any_gps,
            "isCyanWaypoint": is_cyan,
            "navSteer": round(nav_steer, 3),
            "gpsBadgeZh": gps_badge,
            "syncState": sync_state,
            "syncScore": round(sync_score, 3),
            "syncDelta": round(sync_delta, 3),
            "syncPillZh": sync_pill,
        },
        "cvMatch": {
            "hasProbe": cm_has,
            "matched": cm_matched,
            "score": round(cm_score, 4),
            "scorePct": cm_pct,
            "patchNCC": round(cm_ncc, 3),
            "computeMs": round(cm_ms, 3),
            "peakX": round(float(lm.get("peakX") or 0.0), 3),
            "peakY": round(float(lm.get("peakY") or 0.0), 3),
            "badgeZh": ("🟢 命中 HIT" if cm_matched else "⚪ 未達門檻") if cm_has else "⚪ 待命",
            "summaryZh": cm_summary,
        },
        "causalBanner": {
            "categoryZh": cat_zh,
            "headlineZh": headline_zh,
            "sublineZh": subline_zh,
        },
    }


def _load_static_call_graph() -> Dict[str, Any]:
    """Load config/fsm/fsm_call_graph.json cached by mtime so Tab 2 & /api/v3/fsm_lamps serve the full SF/GF Call Graph."""
    global _static_call_graph_cache
    cg_path = PROJECT_ROOT / "config" / "fsm" / "fsm_call_graph.json"
    try:
        st = cg_path.stat()
    except OSError:
        return _static_call_graph_cache[1] or {}
    if _static_call_graph_cache[1] and st.st_mtime == _static_call_graph_cache[0]:
        return _static_call_graph_cache[1]
    try:
        parsed = json.loads(cg_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            _static_call_graph_cache = (st.st_mtime, parsed)
            return parsed
    except Exception:
        pass
    return _static_call_graph_cache[1] or {}


def _build_fsm_lamps_payload(raw_status: Dict[str, Any], v3: Dict[str, Any]) -> Dict[str, Any]:
    ai_on = bool(v3.get("aiRunning", raw_status.get("aiRunning", False)))
    is_hum = bool(v3.get("humanTakeover", False))
    min_fsm = v3.get("minimalFSM") or {}
    min_active = bool(min_fsm.get("active", False))
    entry_skill = str(min_fsm.get("entrySkill") or "")
    last_tag = str(min_fsm.get("lastTag") or "")
    step_count = int(min_fsm.get("stepCount") or 0)
    emerg_stop = bool(min_fsm.get("emergencyStop", False))
    stop_reason = str(min_fsm.get("stopReason") or "")
    guard_flags = min_fsm.get("guardFlags") or {}
    static_loaded = bool(min_fsm.get("staticGuardsLoadedFromDisk", True))
    active_stack: List[str] = [
        str(x) for x in (min_fsm.get("activeCallStack") or []) if str(x)
    ]
    if min_active and not active_stack and entry_skill:
        active_stack = [entry_skill]
    active_stack_set = set(active_stack)
    raw_counts = min_fsm.get("callCounts") or {}
    call_counts: Dict[str, int] = {
        str(k): int(v) for k, v in raw_counts.items() if isinstance(v, (int, float))
    } if isinstance(raw_counts, dict) else {}
    raw_transitions = min_fsm.get("recentTransitions") or []
    recent_transitions: List[Dict[str, Any]] = [
        t for t in raw_transitions if isinstance(t, dict)
    ] if isinstance(raw_transitions, list) else []

    if is_hum:
        control_owner = "human_takeover"
    elif ai_on and min_active:
        control_owner = "minimal_fsm"
    elif ai_on:
        control_owner = "v3_policy"
    else:
        control_owner = "idle"

    # Top-3 S1 self-perception probabilities
    probs = v3.get("s1StateProbs13") or []
    scored = []
    for i, lbl in enumerate(_S1_LABELS_ZH):
        p = max(0.0, min(1.0, float(probs[i]) if i < len(probs) else 0.0))
        scored.append({"idx": i, "label": lbl, "pct": int(round(p * 100)), "prob": round(p, 4)})
    scored.sort(key=lambda x: x["prob"], reverse=True)

    # Unified 6-Stage Roadmap (merges 6-stage progress + S2 intentChain)
    chain = v3.get("intentChain") or [
        {"id": "find_car", "titleZh": "1. 找車", "bankKey": "scan_surroundings"},
        {"id": "approach_car", "titleZh": "2. 貼近車門", "bankKey": "approach_car"},
        {"id": "enter_and_hotwire", "titleZh": "3. 上車/勾鎖/點火", "bankKey": "interact_unlock"},
        {"id": "mark_paynspray_map", "titleZh": "4. 地圖標記噴漆店", "bankKey": "hold_position"},
        {"id": "drive_to_paynspray", "titleZh": "5. 開車赴噴漆店", "bankKey": "drive_straight"},
        {"id": "sell_car_menu", "titleZh": "6. 噴漆店賣車", "bankKey": "hold_position"},
    ]
    cur_idx = max(0, min(max(0, len(chain) - 1), int(v3.get("activeIntentIndex") or 0)))
    prog_str = str(v3.get("intentProgress") or "").lower()
    done_all = (len(chain) > 0 and cur_idx == len(chain) - 1 and prog_str in ("done", "completed"))
    stages_out = []
    for idx, node in enumerate(chain):
        state = "done" if (done_all or idx < cur_idx) else ("active" if idx == cur_idx else "pending")
        stages_out.append({
            "index": idx,
            "stageNum": idx + 1,
            "id": str(node.get("id") or f"stage_{idx+1}"),
            "titleZh": str(node.get("titleZh") or node.get("id") or f"階段 {idx+1}"),
            "bankKey": str(node.get("bankKey") or ""),
            "state": state,
            "lit": state == "active",
        })
    cur_stage = stages_out[cur_idx] if stages_out else {"id": "-", "titleZh": "-"}
    progress_pct = 100 if done_all else (int(round(((cur_idx + 1) / len(stages_out)) * 100)) if stages_out else 0)

    static_cg = _load_static_call_graph()
    cg_nodes = static_cg.get("nodes") or []
    cg_edges = static_cg.get("edges") or []
    stage_masks = static_cg.get("stageActionMasks") or {}
    sf_nodes_static = [n for n in cg_nodes if isinstance(n, dict) and n.get("kind") == "sf"]
    if not sf_nodes_static:
        sf_nodes_static = [{"id": k, "kind": "sf", "tier": "atomic", "label": k} for k in _SKILL_TITLES_ZH]

    # 1. True Slot 2 SF Skill Nodes (all 12 SFs — legacy S0 13-rule engine retired!)
    skill_lamps: List[Dict[str, Any]] = []
    leaf_skill = active_stack[-1] if active_stack else ""
    for sf in sf_nodes_static:
        sid = str(sf.get("id") or "")
        in_stack = bool(min_active and sid in active_stack_set)
        stack_depth = active_stack.index(sid) if in_stack and sid in active_stack else -1
        c_cnt = int(call_counts.get(sid, 0))
        is_entry = (entry_skill == sid)
        is_leaf = (in_stack and leaf_skill == sid)
        loop_badge = str(sf.get("loopShortBadge") or sf.get("loopBadge") or "")
        if in_stack:
            role_txt = f"⚡ 執行中 (深度#{stack_depth + 1})" + (f" · {last_tag}" if is_leaf and last_tag else "")
        elif c_cnt > 0:
            role_txt = f"↩ 已呼叫 {c_cnt} 次 · 待命"
        elif is_entry:
            role_txt = "🟡 入口就緒"
        else:
            role_txt = "⚪ 已註冊就緒"
        skill_lamps.append({
            "id": sid,
            "kind": "js_skill",
            "tier": str(sf.get("tier") or "atomic"),
            "title": _SKILL_TITLES_ZH.get(sid, f"🧩 {sid}"),
            "loaded": True,
            "lit": in_stack,
            "inCallStack": in_stack,
            "isLeaf": is_leaf,
            "stackDepth": stack_depth,
            "callCount": c_cnt,
            "hasSelfLoop": bool(sf.get("hasSelfLoop")),
            "loopBadge": loop_badge,
            "stages": sf.get("stages") or [],
            "returnOutcomes": sf.get("returnOutcomes") or [],
            "file": str(sf.get("file") or ""),
            "line": int(sf.get("line") or 0),
            "lastTag": last_tag if is_leaf else "",
            "count": c_cnt,
            "status": role_txt,
        })

    # 2. True Slot 1 GF Envelope Rules (K2, K3, K4, K5, K6 — dead legacy S0 ruleEngine retired!)
    guard_lamps: List[Dict[str, Any]] = []
    wd = v3.get("watchdogK1K5") or {}
    k3_wd = wd.get("k3") or {}
    k4_wd = wd.get("k4") or {}
    k5_wd = wd.get("k5") or {}
    k2_trig = bool(emerg_stop and "K2" in stop_reason)
    k3_trig = bool(guard_flags.get("k3NeedsHotwire") or k3_wd.get("alert"))
    k4_trig = bool(k4_wd.get("alert") or (emerg_stop and "K4" in stop_reason))
    k5_trig = bool(k5_wd.get("alert") or (emerg_stop and "K5" in stop_reason))
    k6_stage = str(guard_flags.get("actionMaskStage") or "none")
    k6_blocked = int(guard_flags.get("actionMaskBlockedCount") or 0)
    k6_active = bool(k6_stage and k6_stage != "none")
    k6_mask_spec = stage_masks.get(k6_stage) or {}
    k6_allow_summary = ", ".join(
        [a.upper() for a in (k6_mask_spec.get("allowAxes") or [])]
        + list(k6_mask_spec.get("allowButtons") or [])
    ) or "無"

    for gid, rule_id, title, armed, trig, lit, cnt, st_txt in [
        (
            "gf_k2", "K2", "🛑 K2 零位移急停 (30s)",
            static_loaded, k2_trig, k2_trig, 1 if k2_trig else 0,
            stop_reason if k2_trig else "60Hz 監控中 (>=30s 零位移急停)",
        ),
        (
            "gf_k3", "K3", "🔑 K3 未點火回授 (8s)",
            static_loaded, k3_trig, k3_trig, 1 if k3_trig else 0,
            f"╍╍► k3NeedsHotwire=true ({k3_wd.get('unignitedSec', 8)}s)" if k3_trig else f"60Hz 監控中 ({k3_wd.get('unignitedSec', 0)}s / 8s)",
        ),
        (
            "gf_k4", "K4", "🌊 K4 水中卡死守衛 (30s)",
            static_loaded, k4_trig, k4_trig, 1 if k4_trig else 0,
            stop_reason if k4_trig else f"60Hz 監控中 ({k4_wd.get('waterStallSec', 0)}s / 30s)",
        ),
        (
            "gf_k5", "K5", "⏱️ K5 單態逾時上限 (30s)",
            static_loaded, k5_trig, k5_trig, 1 if k5_trig else 0,
            stop_reason if k5_trig else f"60Hz 監控中 ({k5_wd.get('dwellSec', 0)}s / 30s)",
        ),
        (
            "gf_k6", "K6", "🛡️ K6 9階段按鍵硬遮罩 (60Hz)",
            static_loaded, k6_blocked > 0 and k6_active, k6_active, k6_blocked,
            f"階段={k6_stage} [允許: {k6_allow_summary}] · 已攔截 {k6_blocked}" if k6_active else f"9 階段白名單待命 · 累計攔截 {k6_blocked}",
        ),
    ]:
        guard_lamps.append({
            "id": gid,
            "ruleId": rule_id,
            "kind": "static_guard",
            "title": title,
            "armed": armed,
            "triggered": trig,
            "lit": lit,
            "count": cnt,
            "status": st_txt,
        })

    s1_raw = str(v3.get("s1State") or "unknown")
    fsm_ov = str(v3.get("fsmOverride") or "NONE")

    return {
        "ok": True,
        "ts": round(time.time(), 3),
        "retiredLegacyS0Rules": True,
        "modelVersion": str(v3.get("modelVersion") or "V3.3-FlowWarp-PhysRisk"),
        "connected": bool(v3.get("connected", raw_status.get("connected", False))),
        "aiRunning": ai_on,
        "perceptionRunning": bool(v3.get("perceptionRunning", raw_status.get("perceptionRunning", False))),
        "controlOwner": control_owner,
        "fsmOverride": fsm_ov,
        "selfPerception": {
            "s1State": s1_raw,
            "s1StateZh": str(v3.get("s1StateZh") or "❓ 辨識中"),
            "top3States": scored[:3],
            "qte": str(v3.get("s1QTE") or "none"),
            "qteConfidence": round(float(v3.get("qteConfidence") or 0.0), 3),
            "egoSpeed": round(float(v3.get("egoSpeed") or 0.0), 4),
            "closingRateC": round(float(v3.get("closingRateC") or 0.0), 4),
            "depthCue6": v3.get("depthCue6") or [0, 0, 0, 0, 0, 0],
            "flowMagMean": round(float(v3.get("flowMagMean") or 0.0), 5),
            "hasGpsAux": bool(v3.get("hasGpsAux", False)),
            "navSteerAux": round(float(v3.get("navSteerAux") or 0.0), 3),
            "minimapNavSteer": round(float(v3.get("minimapNavSteer") or 0.0), 3),
            "minimapGpsConf": round(float(v3.get("minimapGpsConf") or 0.0), 3),
            "corridorDepth9": v3.get("corridorDepth9") or [],
            "corridorRoad9": v3.get("corridorRoad9") or [],
            "roadFrac": round(float(v3.get("roadFrac") or 0.0), 3),
            "minimapVisible": bool(v3.get("minimapVisible", True)),
            "hasRoad": bool(v3.get("hasRoad", False)),
            "roadCenterX": round(float(v3.get("roadCenterX") or 0.0), 3),
            "motionEma": round(float(v3.get("motionEma") or 0.0), 4),
            "minimapNav": v3.get("minimapNav") or {},
        },
        "roadmap": {
            "goal": str(v3.get("goal") or "-"),
            "currentStageIndex": cur_idx,
            "currentStageNum": cur_idx + 1,
            "totalStages": len(stages_out),
            "currentStageId": cur_stage["id"],
            "currentStageTitleZh": cur_stage["titleZh"],
            "progressPct": progress_pct,
            "stageRegressionCount": int(v3.get("stageRegressionCount") or 0),
            "stages": stages_out,
        },
        "minimalFSM": {
            "active": min_active,
            "initialized": bool(min_fsm.get("initialized", False)),
            "entrySkill": entry_skill,
            "activeCallStack": active_stack,
            "callCounts": call_counts,
            "recentTransitions": recent_transitions,
            "guardFlags": guard_flags,
            "lastTag": last_tag,
            "lastAction": min_fsm.get("lastAction") or {},
            "lastMatch": min_fsm.get("lastMatch") or {},
            "stepCount": step_count,
            "emergencyStop": emerg_stop,
            "stopReason": stop_reason,
            "staticGuardsLoadedFromDisk": static_loaded,
            "hfsm": min_fsm.get("hfsm") if isinstance(min_fsm.get("hfsm"), dict) else None,
            "hfsmPhase": min_fsm.get("hfsmPhase"),
            "hfsmCode": min_fsm.get("hfsmCode"),
            "hfsmLabel": min_fsm.get("hfsmLabel"),
            "hfsmCallStack": min_fsm.get("hfsmCallStack") if isinstance(min_fsm.get("hfsmCallStack"), list) else [],
            "hfsmReturnTo": min_fsm.get("hfsmReturnTo") or "",
            "hfsmTriedPlaybooks": min_fsm.get("hfsmTriedPlaybooks") if isinstance(min_fsm.get("hfsmTriedPlaybooks"), list) else [],
            "hfsmLoopAlert": min_fsm.get("hfsmLoopAlert") if isinstance(min_fsm.get("hfsmLoopAlert"), dict) else None,
            "hfsmHotspots": min_fsm.get("hfsmHotspots") if isinstance(min_fsm.get("hfsmHotspots"), dict) else None,
            "hfsmCompletedCodes": min_fsm.get("hfsmCompletedCodes") if isinstance(min_fsm.get("hfsmCompletedCodes"), list) else [],
            "hfsmHistory": min_fsm.get("hfsmHistory") if isinstance(min_fsm.get("hfsmHistory"), list) else [],
        },
        "meaning": _build_v3_meaning_summary(v3, raw_status),
        "lease": _read_ps5_lease_payload(raw_status, v3),
        "callGraph": {
            "summary": static_cg.get("summary") or {},
            "nodes": cg_nodes,
            "edges": cg_edges,
            "stageActionMasks": stage_masks,
            "activeCallStack": active_stack,
            "callCounts": call_counts,
            "recentTransitions": recent_transitions,
            "editorUrl": "/api/v3/fsm/graph.html?autolive=1",
        },
        "skillFsmLamps": skill_lamps,
        "guardFsmLamps": guard_lamps,
        "litSkills": [x["id"] for x in skill_lamps if x["lit"]],
        "litGuards": [x["id"] for x in guard_lamps if x["triggered"]],
        "armedGuards": [x["id"] for x in guard_lamps if x["armed"]],
    }


@app.get("/api/v3/fsm/status")
async def api_v3_fsm_status() -> Response:
    return await _cached_upstream_get("v3_fsm_status", "/api/v3/fsm/status", 0.060, "application/json", timeout=1.5, empty_204=False)


@app.get("/api/v3/fsm/graph")
async def api_v3_fsm_graph() -> Response:
    res = await _cached_upstream_get("v3_fsm_graph", "/api/v3/fsm/graph", 0.120, "application/json", timeout=1.8, empty_204=False)
    if res.status_code == 200:
        return res
    cg = _load_static_call_graph()
    if cg:
        out = dict(cg)
        out["ok"] = True
        out["graphSource"] = "gateway_disk_fallback"
        return JSONResponse(out, headers={"Cache-Control": "no-store"})
    return res


@app.get("/api/v3/fsm/graph.html")
async def api_v3_fsm_graph_html() -> Response:
    html_path = PROJECT_ROOT / "world_model" / "v3_live_audit" / "fsm_call_graph.html"
    if html_path.is_file():
        return HTMLResponse(html_path.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})
    assert _client is not None
    try:
        r = await _client.get(f"{UPSTREAM}/api/v3/fsm/graph.html", timeout=2.0)
        return Response(content=r.content, status_code=r.status_code, media_type="text/html; charset=utf-8")
    except Exception as exc:
        return Response(content=f"fsm_call_graph.html unavailable: {exc}", status_code=502, media_type="text/plain")


@app.get("/api/v3/fsm/overrides")
async def api_v3_fsm_overrides_get() -> Response:
    assert _client is not None
    try:
        r = await _client.get(f"{UPSTREAM}/api/v3/fsm/overrides", timeout=2.0)
        return Response(content=r.content, status_code=r.status_code, media_type="application/json", headers={"Cache-Control": "no-store"})
    except Exception:
        ov_path = PROJECT_ROOT / "config" / "fsm" / "fsm_node_overrides.json"
        if ov_path.is_file():
            try:
                data = json.loads(ov_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data["ok"] = True
                    return JSONResponse(data, headers={"Cache-Control": "no-store"})
            except Exception:
                pass
        return JSONResponse({"ok": False, "error": "upstream unreachable"}, status_code=502)


@app.post("/api/v3/fsm/overrides")
async def api_v3_fsm_overrides_post(request: Request) -> Response:
    body = await request.body()
    assert _client is not None
    try:
        r = await _client.post(
            f"{UPSTREAM}/api/v3/fsm/overrides",
            content=body,
            headers={"Content-Type": "application/json"},
            timeout=3.0,
        )
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.get("/api/v3/minimap_nav")
async def api_v3_minimap_nav() -> Response:
    return await _cached_upstream_get("v3_minimap_nav", "/api/v3/minimap_nav", 0.060, "application/json", timeout=1.5, empty_204=False)


@app.get("/api/v3/bev/config")
async def api_v3_bev_config_get() -> Response:
    assert _client is not None
    try:
        r = await _client.get(f"{UPSTREAM}/api/v3/bev/config", timeout=2.0)
        return Response(content=r.content, status_code=r.status_code, media_type="application/json", headers={"Cache-Control": "no-store"})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.post("/api/v3/bev/config")
async def api_v3_bev_config_post(request: Request) -> Response:
    body = await request.body()
    assert _client is not None
    try:
        r = await _client.post(
            f"{UPSTREAM}/api/v3/bev/config",
            content=body,
            headers={"Content-Type": "application/json"},
            timeout=2.0,
        )
        return Response(content=r.content, status_code=r.status_code, media_type="application/json", headers={"Cache-Control": "no-store"})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.get("/api/v3/bev25cm")
async def api_v3_bev25cm(slim: int = 0) -> Response:
    if slim:
        return await _cached_upstream_get(
            "v3_bev25cm_slim",
            "/api/v3/bev25cm?slim=1",
            0.065,
            "application/json",
            timeout=1.2,
            empty_204=False,
        )
    return await _cached_upstream_get("v3_bev25cm", "/api/v3/bev25cm", 0.060, "application/json", timeout=1.5, empty_204=False)


@app.get("/api/v3/bev25cm.png")
async def api_v3_bev25cm_png() -> Response:
    return await _cached_upstream_get("v3_bev25cm_png", "/api/v3/bev25cm.png", 0.080, "image/png", timeout=1.8, empty_204=False)


@app.get("/api/v3/gpu/features")
async def api_v3_gpu_features_get(eval: int = 1) -> Response:
    assert _client is not None
    qs = f"?eval={1 if eval else 0}"
    try:
        r = await _client.get(f"{UPSTREAM}/api/v3/gpu/features{qs}", timeout=2.0)
        return Response(content=r.content, status_code=r.status_code, media_type="application/json", headers={"Cache-Control": "no-store"})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc), "features": []}, status_code=502)


@app.post("/api/v3/gpu/features")
async def api_v3_gpu_features_post(request: Request) -> Response:
    body = await request.body()
    assert _client is not None
    try:
        r = await _client.post(
            f"{UPSTREAM}/api/v3/gpu/features",
            content=body,
            headers={"Content-Type": "application/json"},
            timeout=3.0,
        )
        return Response(content=r.content, status_code=r.status_code, media_type="application/json", headers={"Cache-Control": "no-store"})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.delete("/api/v3/gpu/features")
async def api_v3_gpu_features_delete(request: Request, id: str = "") -> Response:
    body = await request.body()
    assert _client is not None
    qs = f"?id={id}" if id else ""
    try:
        r = await _client.request(
            "DELETE",
            f"{UPSTREAM}/api/v3/gpu/features{qs}",
            content=body if body else None,
            headers={"Content-Type": "application/json"} if body else None,
            timeout=3.0,
        )
        return Response(content=r.content, status_code=r.status_code, media_type="application/json", headers={"Cache-Control": "no-store"})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.delete("/api/v3/gpu/features/{feature_id}")
async def api_v3_gpu_features_delete_by_id(feature_id: str) -> Response:
    assert _client is not None
    try:
        r = await _client.delete(f"{UPSTREAM}/api/v3/gpu/features/{feature_id}", timeout=3.0)
        return Response(content=r.content, status_code=r.status_code, media_type="application/json", headers={"Cache-Control": "no-store"})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.get("/api/v3/lease")
async def api_v3_lease() -> JSONResponse:
    v3_data: Dict[str, Any] = {}
    hit = _proxy_cache.get("v3_status")
    if hit is not None and hit[1] == 200:
        try:
            v3_data = json.loads(hit[2])
        except Exception:
            v3_data = {}
    async with _cache_lock:
        raw = dict(_cached_raw)
    payload = _read_ps5_lease_payload(raw, v3_data)
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


def _humanize_clip_title(clip: Dict[str, Any]) -> str:
    sum_zh = str(clip.get("summaryZh") or "").strip()
    if sum_zh:
        return sum_zh
    nf = str(clip.get("namedFile") or "")
    stem = Path(nf).stem
    stem = re.sub(r"^\d{8}_\d{4}_epoch\d+_", "", stem)
    stem = stem.replace("_evidence10s", "").replace("_", " ").strip()
    return stem[:52] if stem else nf[:52]


def _load_featured_clips_by_epoch() -> tuple[Dict[int, List[Dict[str, Any]]], Dict[int, str], str]:
    by_epoch: Dict[int, List[Dict[str, Any]]] = {}
    chart_drive_by_epoch: Dict[int, str] = {}
    drive_root_url = ""
    if not SPRINT_MANIFEST_PATH.exists():
        return by_epoch, chart_drive_by_epoch, drive_root_url
    try:
        manifest = json.loads(SPRINT_MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception:
        return by_epoch, chart_drive_by_epoch, drive_root_url
    if not isinstance(manifest, dict):
        return by_epoch, chart_drive_by_epoch, drive_root_url

    gd = manifest.get("googleDrive") or {}
    if isinstance(gd, dict):
        drive_root_url = str(gd.get("rootFolderUrl") or "")

    epochs_obj = manifest.get("epochs") or {}
    if isinstance(epochs_obj, dict):
        for ep_val in epochs_obj.values():
            if not isinstance(ep_val, dict):
                continue
            ep_num = int(ep_val.get("epoch") or 0)
            if ep_num <= 0:
                continue
            cdu = str(ep_val.get("chartDriveUrl") or "").strip()
            if cdu:
                chart_drive_by_epoch[ep_num] = cdu

    raw_clips = manifest.get("clips") or []
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    if isinstance(raw_clips, list):
        for c in raw_clips:
            if not isinstance(c, dict):
                continue
            bucket = str(c.get("bucket") or "")
            if bucket not in ALLOWED_SCOREBOARD_CLIP_BUCKETS:
                continue
            ep_num = int(c.get("epoch") or 0)
            if ep_num <= 0:
                continue
            grouped.setdefault(ep_num, []).append(c)

    bucket_rank = {
        "gold_sell_runs": 0,
        "gold_survival_recoveries": 1,
        "gold_corridor_and_nearmiss": 2,
        "evidence_before_fix": 3,
    }

    def _serialize_clip(c: Dict[str, Any]) -> Dict[str, Any]:
        bucket = str(c.get("bucket") or "")
        kind_val = str(c.get("kind") or "").lower()
        is_gold = (kind_val == "highlight") or bucket.startswith("gold_")
        nf = str(c.get("namedFile") or "")
        local_candidate: Optional[Path] = None
        for raw_p in (c.get("localPath"), c.get("absPath")):
            if raw_p:
                p = Path(str(raw_p))
                if p.exists() and p.is_file():
                    local_candidate = p
                    break
        if local_candidate is None and c.get("relPath"):
            p = SPRINT_DATASET_DIR / str(c.get("relPath"))
            if p.exists() and p.is_file():
                local_candidate = p
        if local_candidate is None and bucket and nf:
            p = SPRINT_DATASET_DIR / bucket / Path(nf).name
            if p.exists() and p.is_file():
                local_candidate = p

        has_local = False
        local_url = ""
        if local_candidate is not None:
            try:
                rel = local_candidate.resolve().relative_to(SPRINT_DATASET_DIR.resolve())
                if len(rel.parts) == 2 and rel.parts[0] in ALLOWED_SCOREBOARD_CLIP_BUCKETS:
                    has_local = True
                    local_url = f"/api/v3/scoreboard/clip/{rel.parts[0]}/{rel.parts[1]}"
            except Exception:
                pass

        dur = float(c.get("retainedDurationSec") or c.get("durationSec") or 0.0)
        badge = str(c.get("badge") or ("🎬 Highlight" if is_gold else "🔍 Evidence"))
        return {
            "role": "highlight" if is_gold else "evidence",
            "badge": badge,
            "bucket": bucket,
            "namedFile": nf,
            "title": _humanize_clip_title(c),
            "durationSec": round(dur, 1),
            "driveUrl": str(c.get("driveUrl") or ""),
            "localUrl": local_url,
            "hasLocal": has_local,
        }

    # Prefer curated manifest["epochs"][epoch_NN]["featuredClips"] when provided by data-steward
    if isinstance(epochs_obj, dict):
        for ep_val in epochs_obj.values():
            if not isinstance(ep_val, dict):
                continue
            ep_num = int(ep_val.get("epoch") or 0)
            fcs = ep_val.get("featuredClips")
            if ep_num > 0 and isinstance(fcs, list) and fcs:
                by_epoch[ep_num] = [_serialize_clip(c) for c in fcs[:3] if isinstance(c, dict)]

    for ep_num, clist in grouped.items():
        if ep_num in by_epoch and by_epoch[ep_num]:
            continue
        golds = [c for c in clist if str(c.get("bucket") or "").startswith("gold_")]
        evids = [c for c in clist if str(c.get("bucket") or "") == "evidence_before_fix"]
        golds.sort(key=lambda c: (bucket_rank.get(str(c.get("bucket") or ""), 9), -float(c.get("retainedDurationSec") or 0.0)))
        evids.sort(key=lambda c: -float(c.get("retainedDurationSec") or 0.0))
        picked: List[Dict[str, Any]] = []
        if golds:
            picked.append(golds[0])
        if evids:
            picked.append(evids[0])
        elif len(golds) >= 2:
            picked.append(golds[1])
        if not picked and evids:
            picked = evids[:2]
        elif len(picked) == 1 and len(evids) >= 2 and not golds:
            picked.append(evids[1])
        by_epoch[ep_num] = [_serialize_clip(c) for c in picked[:2]]

    return by_epoch, chart_drive_by_epoch, drive_root_url


def _derive_epoch_insights(ep: Dict[str, Any]) -> List[str]:
    """Return 2-3 concise Traditional Chinese insight bullets (<= 28 chars each)."""
    raw = ep.get("insights")
    if isinstance(raw, list):
        cleaned = [str(x).strip() for x in raw if str(x).strip()]
        if cleaned:
            return cleaned[:3]
    out: List[str] = []
    sc = float(ep.get("finalScore") or 0.0)
    pk = float(ep.get("peakScore") or 0.0)
    td = float(ep.get("T_dead_min") or 0.0)
    ue = float(ep.get("U_eff_pct") or 0.0)
    sells = int(ep.get("sells") or 0)
    st = int(ep.get("steals") or 0)
    gps = int(ep.get("gpsLocks") or 0)
    sv = int(ep.get("survivals") or 0)
    fail = str(ep.get("topFailureCause") or "").strip()

    if sells > 0:
        out.append(f"成功賣車 {sells} 輛！得分 {sc:,.0f}")
    elif sc >= 12000:
        out.append(f"高分爆發 {sc:,.0f}（U_eff {ue:.0f}%）")
    elif sc >= 7000:
        out.append(f"穩健推進 {sc:,.0f}，峰值 {pk:,.0f}")
    elif sc < 0:
        out.append(f"失分轉負 {sc:,.0f}（T_dead {td:.1f}m）")
    else:
        out.append(f"終盤 {sc:,.0f}，有效率 {ue:.0f}%")

    if td <= 0.35:
        out.append(f"極致低死時 T_dead 僅 {td*60:.0f}s")
    elif st > 0 or gps > 0 or sv > 0:
        out.append(f"完成 {st} 偷車 / {gps} 導航 / {sv} 逃生")

    if fail and fail.lower() not in ("none", "none (clean)"):
        fl = fail.lower()
        if "water" in fl:
            out.append("主瓶頸：水域落水延遲上岸")
        elif "wall" in fl or "pillar" in fl:
            out.append("主瓶頸：卡牆/柱子滯留耗時")
        elif "pause" in fl:
            out.append("主瓶頸：誤觸暫停選單干擾")
        elif "busted" in fl or "wasted" in fl:
            out.append("主瓶頸：遭警逮捕或重生扣分")
        elif "stall" in fl:
            out.append("主瓶頸：原地停滯缺乏位移")
        else:
            out.append(f"主瓶頸：{fail[:20]}")
    else:
        out.append("全程無重大失誤，表現潔淨")
    return out[:3]


VERIFIED_HISTORICAL_SELL_AUDITS: Dict[int, Dict[str, Any]] = {
    110: {
        "verifiedSells": 1,
        "payoutUsd": 2230,
        "distKm": None,
        "tier": "legacy_verified",
        "noteZh": "歷史首賣人工實證 +$2,230（舊版 V1 跑分器漏抓短彈窗，原帳面維持 0）",
    },
    149: {
        "verifiedSells": 1,
        "payoutUsd": 3340,
        "distKm": 0.05,
        "tier": "<1km",
        "noteZh": "歷史第二賣人工實證 +$3,340（0.05km <1km 短途；舊版 V1 漏抓短彈窗，原帳面維持 0）",
    },
}


def _compute_rolling5_skill(
    history_all: List[Dict[str, Any]],
    enriched_history: List[Dict[str, Any]],
    live_data: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute 5-Epoch Rolling Capability Trend separating driving skill from single-epoch luck."""
    recent5 = enriched_history[-5:]
    window_ids = [int(e.get("epochId") or 0) for e in recent5]

    def _is_v2_entry(e: Dict[str, Any]) -> bool:
        return int(e.get("scoreVersion") or 0) >= 2 or (e.get("Q_drive") is not None and e.get("distClosedKm") is not None)

    v2_recent = [e for e in recent5 if _is_v2_entry(e)]
    live_cur = (live_data or {}).get("current") if isinstance(live_data, dict) else {}
    live_cur = live_cur if isinstance(live_cur, dict) else {}
    live_is_v2 = bool(
        isinstance(live_data, dict)
        and (int(live_data.get("scoreVersion") or 0) >= 2 or ("Q_drive" in live_cur and "distClosedKm" in live_cur))
    )

    def _mean_key(items: List[Dict[str, Any]], key: str, digits: int = 2) -> Optional[float]:
        vals = [float(x[key]) for x in items if x.get(key) is not None and math.isfinite(float(x[key]))]
        if not vals:
            return None
        return round(sum(vals) / len(vals), digits)

    if v2_recent:
        source = "rolling5_v2"
        avg_dist = _mean_key(v2_recent, "distClosedKm", 2)
        avg_crash = _mean_key(v2_recent, "crashesPerMin", 2)
        avg_flips = _mean_key(v2_recent, "flipsPerSec", 3)
        avg_speed = _mean_key(v2_recent, "meanCruiseSpeed", 3)
        avg_q = _mean_key(v2_recent, "Q_drive", 2)
    elif live_is_v2:
        source = "live_v2"
        avg_dist = round(float(live_cur.get("distClosedKm") or 0.0), 2)
        avg_crash = round(float(live_cur.get("crashesPerMin") or 0.0), 2)
        avg_flips = round(float(live_cur.get("flipsPerSec") or 0.0), 3)
        avg_speed = round(float(live_cur.get("meanCruiseSpeed") or 0.0), 3)
        avg_q = round(float(live_cur.get("Q_drive") or 1.0), 2)
    else:
        source = "pending_v2"
        avg_dist = None
        avg_crash = None
        avg_flips = None
        avg_speed = None
        avg_q = None

    sells_over_1km_5 = sum(int(e.get("sellsOver1km") or 0) for e in recent5)
    sells_short_1km_5 = sum(int(e.get("sellsShort1km") or 0) for e in recent5)
    verified_sells_5 = 0
    for e in recent5:
        raw_s = int(e.get("sells") or 0)
        aud = e.get("verifiedSellAudit") if isinstance(e.get("verifiedSellAudit"), dict) else None
        verified_sells_5 += raw_s if raw_s > 0 else int((aud or {}).get("verifiedSells") or 0)

    total_sells_over_1km = sum(int(e.get("sellsOver1km") or 0) for e in history_all)
    total_verified_sells = 0
    for e in history_all:
        eid = int(e.get("epochId") or 0)
        raw_s = int(e.get("sells") or 0)
        aud = VERIFIED_HISTORICAL_SELL_AUDITS.get(eid)
        total_verified_sells += raw_s if raw_s > 0 else int((aud or {}).get("verifiedSells") or 0)

    return {
        "source": source,
        "windowCount": len(recent5),
        "v2Count": len(v2_recent),
        "windowEpochIds": window_ids,
        "windowLabel": f"E{window_ids[0]:02d}–E{window_ids[-1]:02d}" if window_ids else "-",
        "avgDistClosedKm": avg_dist,
        "avgCrashesPerMin": avg_crash,
        "avgFlipsPerSec": avg_flips,
        "avgCruiseSpeed": avg_speed,
        "avgQDrive": avg_q,
        "sellsOver1km": sells_over_1km_5,
        "sellsShort1km": sells_short_1km_5,
        "verifiedSells5": verified_sells_5,
        "totalSellsOver1km": total_sells_over_1km,
        "totalVerifiedSells": total_verified_sells,
        "avgFinalScore": _mean_key(recent5, "finalScore", 1),
        "avgUeffPct": _mean_key(recent5, "U_eff_pct", 1),
        "avgTDeadMin": _mean_key(recent5, "T_dead_min", 2),
    }


def _read_scoreboard_payload(raw_status: Dict[str, Any], v3_data: Dict[str, Any]) -> Dict[str, Any]:
    now_local = datetime.now().astimezone()
    cycle_total_sec = 1800
    run_duration_sec = 1500
    sec_in_30m = (now_local.minute % 30) * 60 + now_local.second
    is_run_window = sec_in_30m < run_duration_sec
    phase_label = "RUN 00–25m" if is_run_window else "PIT STOP 25–30m"
    phase_code = "RUN" if is_run_window else "PIT_STOP"
    rem_sec = (run_duration_sec - sec_in_30m) if is_run_window else (cycle_total_sec - sec_in_30m)

    # Compute 24h sprint slot (30-min cycles: 48 slots/24h starting 19:00 local)
    mins_since_19 = ((now_local.hour - 19) % 24) * 60 + now_local.minute
    sprint_slot = (mins_since_19 // 30) + 1 if mins_since_19 < 24 * 60 else 0

    live_data: Optional[Dict[str, Any]] = None
    if SCOREBOARD_LIVE_PATH.exists():
        try:
            live_data = json.loads(SCOREBOARD_LIVE_PATH.read_text(encoding="utf-8"))
        except Exception:
            live_data = None

    history_list: List[Dict[str, Any]] = []
    if SCOREBOARD_HISTORY_PATH.exists():
        try:
            parsed_h = json.loads(SCOREBOARD_HISTORY_PATH.read_text(encoding="utf-8"))
            if isinstance(parsed_h, dict):
                parsed_h = parsed_h.get("epochs") or []
            if isinstance(parsed_h, list):
                history_list = [e for e in parsed_h if isinstance(e, dict)]
        except Exception:
            history_list = []

    charts: List[str] = []
    chart_by_ep: Dict[int, str] = {}
    if SCOREBOARD_CHARTS_DIR.exists():
        try:
            charts = sorted(
                [p.name for p in SCOREBOARD_CHARTS_DIR.glob("*.png") if p.is_file()],
                reverse=True,
            )[:120]
            for cname in charts:
                m_ep = re.match(r"epoch_(\d+)_", cname)
                if m_ep:
                    e_n = int(m_ep.group(1))
                    if e_n not in chart_by_ep:
                        chart_by_ep[e_n] = cname
        except Exception:
            charts = []

    live_stale_sec: Optional[float] = None
    if SCOREBOARD_LIVE_PATH.exists():
        try:
            live_stale_sec = round(max(0.0, time.time() - SCOREBOARD_LIVE_PATH.stat().st_mtime), 1)
        except Exception:
            live_stale_sec = None

    featured_by_epoch, chart_drive_by_epoch, drive_root_url = _load_featured_clips_by_epoch()
    enriched_history: List[Dict[str, Any]] = []
    for entry in history_list[-120:]:
        ep_copy = dict(entry)
        ep_num = int(ep_copy.get("epochId") or 0)
        ep_copy["featuredClips"] = featured_by_epoch.get(ep_num, [])
        if not ep_copy.get("chartFile") and ep_num in chart_by_ep:
            ep_copy["chartFile"] = chart_by_ep[ep_num]
        if ep_num in chart_drive_by_epoch and not ep_copy.get("chartDriveUrl"):
            ep_copy["chartDriveUrl"] = chart_drive_by_epoch[ep_num]
        if ep_num in VERIFIED_HISTORICAL_SELL_AUDITS and int(ep_copy.get("sells") or 0) == 0:
            ep_copy["verifiedSellAudit"] = dict(VERIFIED_HISTORICAL_SELL_AUDITS[ep_num])
        ep_copy["insights"] = _derive_epoch_insights(ep_copy)
        enriched_history.append(ep_copy)

    rolling5 = _compute_rolling5_skill(history_list, enriched_history, live_data)

    return {
        "ok": True,
        "scoreboardVersion": 2,
        "serverTime": now_local.strftime("%Y-%m-%d %H:%M:%S"),
        "rolling5": rolling5,
        "clock": {
            "phase": phase_code,
            "phaseLabel": phase_label,
            "secInCycle": sec_in_30m,
            "remainingSec": rem_sec,
            "cycleTotalSec": cycle_total_sec,
            "runDurationSec": run_duration_sec,
            "sprintSlot": sprint_slot,
            "sprintTotal": 48,
        },
        "upstream": {
            "online": _upstream_online,
            "connected": bool(v3_data.get("connected", raw_status.get("connected", False))),
            "aiRunning": bool(v3_data.get("aiRunning", raw_status.get("aiRunning", False))),
            "perceptionRunning": bool(v3_data.get("perceptionRunning", raw_status.get("perceptionRunning", False))),
            "s1State": str(v3_data.get("s1State") or "-"),
            "motionEma": round(float(v3_data.get("motionEma") or 0.0), 2),
            "gpsDetected": bool(v3_data.get("gpsDetected", False)),
            "fullSFTakeover": bool(v3_data.get("fullSFTakeover", False)),
        },
        "liveStaleSec": live_stale_sec,
        "live": live_data,
        "history": enriched_history,
        "charts": charts,
        "driveRootUrl": drive_root_url,
    }


@app.get("/api/v3/scoreboard")
async def api_v3_scoreboard() -> JSONResponse:
    v3_data: Dict[str, Any] = {}
    hit = _proxy_cache.get("v3_status")
    if hit is not None and hit[1] == 200:
        try:
            v3_data = json.loads(hit[2])
        except Exception:
            v3_data = {}
    async with _cache_lock:
        raw = dict(_cached_raw)
    payload = _read_scoreboard_payload(raw, v3_data)
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/v3/scoreboard/chart/{filename}")
async def api_v3_scoreboard_chart(filename: str) -> Response:
    safe_name = Path(filename).name
    if not safe_name.endswith(".png") or "/" in filename or "\\" in filename or ".." in filename:
        return JSONResponse({"ok": False, "error": "Invalid chart filename"}, status_code=400)
    fpath = SCOREBOARD_CHARTS_DIR / safe_name
    if not fpath.exists() or not fpath.is_file():
        return JSONResponse({"ok": False, "error": "Chart not found"}, status_code=404)
    return Response(content=fpath.read_bytes(), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/v3/scoreboard/clip/{bucket}/{filename}")
async def api_v3_scoreboard_clip(bucket: str, filename: str, request: Request) -> Response:
    if bucket not in ALLOWED_SCOREBOARD_CLIP_BUCKETS:
        return JSONResponse({"ok": False, "error": "Invalid clip bucket"}, status_code=400)
    safe_name = Path(filename).name
    if not safe_name.endswith(".mp4") or "/" in filename or "\\" in filename or ".." in filename:
        return JSONResponse({"ok": False, "error": "Invalid clip filename"}, status_code=400)
    fpath = (SPRINT_DATASET_DIR / bucket / safe_name).resolve()
    try:
        fpath.relative_to(SPRINT_DATASET_DIR.resolve())
    except ValueError:
        return JSONResponse({"ok": False, "error": "Path outside dataset root"}, status_code=400)
    if not fpath.exists() or not fpath.is_file():
        return JSONResponse({"ok": False, "error": "Local clip not found (archived on Google Drive)"}, status_code=404)

    file_size = fpath.stat().st_size
    range_hdr = request.headers.get("range")
    if range_hdr and range_hdr.startswith("bytes="):
        m = re.match(r"bytes=(\d*)-(\d*)", range_hdr)
        if m:
            start = int(m.group(1)) if m.group(1) else 0
            end = int(m.group(2)) if m.group(2) else (file_size - 1)
            start = max(0, min(start, file_size - 1))
            end = max(start, min(end, file_size - 1))
            chunk_len = end - start + 1

            def _iter_range():
                with fpath.open("rb") as fh:
                    fh.seek(start)
                    rem = chunk_len
                    while rem > 0:
                        buf = fh.read(min(65536, rem))
                        if not buf:
                            break
                        rem -= len(buf)
                        yield buf

            return StreamingResponse(
                _iter_range(),
                status_code=206,
                media_type="video/mp4",
                headers={
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(chunk_len),
                    "Cache-Control": "no-store",
                },
            )

    def _iter_full():
        with fpath.open("rb") as fh:
            while True:
                buf = fh.read(65536)
                if not buf:
                    break
                yield buf

    return StreamingResponse(
        _iter_full(),
        status_code=200,
        media_type="video/mp4",
        headers={
            "Accept-Ranges": "bytes",
            "Content-Length": str(file_size),
            "Cache-Control": "no-store",
        },
    )


@app.get("/api/v3/fsm_lamps")
async def api_v3_fsm_lamps() -> JSONResponse:
    res = await _cached_upstream_get("v3_status", "/api/v3/status", 0.060, "application/json", timeout=1.8, empty_204=False)
    if res.status_code != 200:
        return JSONResponse({"ok": False, "error": f"upstream status {res.status_code}"}, status_code=502)
    try:
        v3_data = json.loads(res.body)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)
    async with _cache_lock:
        raw = dict(_cached_raw)
    payload = _build_fsm_lamps_payload(raw, v3_data)
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/v3/status")
@app.get("/api/v22/status")
async def api_v3_status() -> Response:
    return await _cached_upstream_get("v3_status", "/api/v3/status", 0.060, "application/json", timeout=1.8, empty_204=False)


@app.post("/api/v3/perception/start")
@app.post("/api/v3/perception/stop")
@app.post("/api/v3/fsm/stop")
async def api_v3_perception_or_fsm_control(request: Request) -> Response:
    body = await request.body()
    path = request.url.path
    assert _client is not None
    if not _upstream_online:
        ok, _ = await _ensure_upstream_app_running(timeout_sec=10.0)
        if not ok:
            return JSONResponse(
                {"ok": False, "error": "無法自動啟動 PS5 AI Studio.app（Port 8766 無回應）"},
                status_code=502,
            )
    try:
        r = await _client.post(
            f"{UPSTREAM}{path}",
            content=body or b"{}",
            headers={"Content-Type": "application/json"},
            timeout=5.0,
        )
        _proxy_cache.pop("v3_status", None)
        try:
            rj = r.json()
            if isinstance(rj, dict):
                async with _cache_lock:
                    if isinstance(rj.get("aiRunning"), bool):
                        _cached_raw["aiRunning"] = rj["aiRunning"]
                    if isinstance(rj.get("perceptionRunning"), bool):
                        _cached_raw["perceptionRunning"] = rj["perceptionRunning"]
        except Exception:
            pass
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.get("/api/v3/depth.jpg")
@app.get("/api/v22/depth.jpg")
async def api_v3_depth_jpg() -> Response:
    return await _cached_upstream_get("v3_depth_jpg", "/api/v3/depth.jpg", 0.050, "image/jpeg", timeout=1.5, empty_204=True)


@app.get("/api/v3/semseg.jpg")
@app.get("/api/v22/semseg.jpg")
async def api_v3_semseg_jpg() -> Response:
    return await _cached_upstream_get("v3_semseg_jpg", "/api/v3/semseg.jpg", 0.050, "image/jpeg", timeout=1.5, empty_204=True)


@app.get("/api/frame.jpg")
async def api_frame_jpg() -> Response:
    return await _cached_upstream_get("frame_jpg", "/api/frame.jpg", 0.030, "image/jpeg", timeout=1.8, empty_204=True)


@app.post("/api/v3/goal")
@app.post("/api/v22/goal")
async def api_v3_goal(request: Request) -> Response:
    body = await request.body()
    assert _client is not None
    try:
        r = await _client.post(
            f"{UPSTREAM}/api/v3/goal",
            content=body,
            headers={"Content-Type": "application/json"},
            timeout=3.0,
        )
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.get("/api/v3/config")
@app.get("/api/v22/config")
async def api_v3_config_get() -> Response:
    assert _client is not None
    try:
        r = await _client.get(f"{UPSTREAM}/api/v3/config", timeout=2.5)
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.post("/api/v3/config")
@app.post("/api/v22/config")
async def api_v3_config(request: Request) -> Response:
    body = await request.body()
    assert _client is not None
    try:
        r = await _client.post(
            f"{UPSTREAM}/api/v3/config",
            content=body,
            headers={"Content-Type": "application/json"},
            timeout=3.0,
        )
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.post("/api/v3/record/start")
@app.post("/api/v22/record/start")
async def api_v3_record_start() -> Response:
    assert _client is not None
    try:
        r = await _client.post(
            f"{UPSTREAM}/api/v3/record/start",
            content=b"{}",
            headers={"Content-Type": "application/json"},
            timeout=5.0,
        )
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.post("/api/v3/record/stop")
@app.post("/api/v22/record/stop")
async def api_v3_record_stop() -> Response:
    assert _client is not None
    try:
        r = await _client.post(
            f"{UPSTREAM}/api/v3/record/stop",
            content=b"{}",
            headers={"Content-Type": "application/json"},
            timeout=8.0,
        )
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.get("/api/v3/rules")
@app.get("/api/v22/rules")
async def api_v3_rules_get() -> Response:
    assert _client is not None
    try:
        r = await _client.get(f"{UPSTREAM}/api/v3/rules", timeout=2.5)
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.post("/api/v3/rules")
@app.post("/api/v22/rules")
async def api_v3_rules_post(request: Request) -> Response:
    body = await request.body()
    assert _client is not None
    try:
        r = await _client.post(
            f"{UPSTREAM}/api/v3/rules",
            content=body,
            headers={"Content-Type": "application/json"},
            timeout=3.0,
        )
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


def _sanitize_hard_example_payload(
    *,
    ground_truth_s1: str,
    sub_label: str,
    button: str,
    lx: float,
    ly: float,
    r2: float,
    l2: float,
    note: str,
) -> tuple[Dict[str, Any], Optional[str]]:
    """Anti-poisoning guard (V3 Red-Team): prevent known bad VLM answers from entering labels.jsonl."""
    btn = (button or "none").strip().lower()
    gt = (ground_truth_s1 or "unknown").strip().lower()
    sub = (sub_label or "manual_stuck_mark").strip().lower()
    note_l = (note or "").lower()
    guard_warning: Optional[str] = None

    if "photo_mode" in sub and btn == "triangle":
        btn = "circle"
        guard_warning = "[PHOTO_MODE_GUARD] 攝影工坊不可標記 triangle，已自動修正為 circle"
    if (gt == "map" or "map_menu" in sub or "wrong_menu" in sub) and btn == "dpad_right":
        if not any(k in note_l for k in ("搜尋噴漆店", "找商店", "設定目的地", "search map")):
            btn = "circle"
            guard_warning = "[EXPLORE_MAP_EXIT_GUARD] 非搜尋地圖卡點不可標記 dpad_right，已自動修正為 circle"

    expected_action: Dict[str, Any] = {
        "button": btn,
        "lx": round(float(lx), 3),
        "ly": round(float(ly), 3),
        "r2": round(float(r2), 3),
        "l2": round(float(l2), 3),
    }
    return expected_action, guard_warning


@app.post("/api/v3/hard_example")
@app.post("/api/v22/hard_example")
async def api_v3_hard_example(request: Request) -> JSONResponse:
    """Capture clean raw /api/frame.jpg + correction instruction and append to v3_hard_examples/labels.jsonl."""
    assert _client is not None
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            payload = {}
    except Exception:
        payload = {}

    # 1. Fetch clean raw frame directly from upstream /api/frame.jpg (ZERO HUD overlay!)
    try:
        fr = await _client.get(f"{UPSTREAM}/api/frame.jpg", timeout=2.5)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"無法向 8766 取得乾淨原圖: {exc}"}, status_code=502)
    if fr.status_code != 200 or not fr.content or len(fr.content) < 512 or not fr.content.startswith(b"\xff\xd8"):
        return JSONResponse(
            {"ok": False, "error": f"上游 /api/frame.jpg 無可用乾淨畫面 (HTTP {fr.status_code}, {len(fr.content)}B)"},
            status_code=503,
        )

    # 2. Fetch live V3 status snapshot (best-effort)
    status_snap: Dict[str, Any] = {}
    try:
        sr = await _client.get(f"{UPSTREAM}/api/v3/status", timeout=2.0)
        if sr.status_code == 200:
            status_snap = sr.json()
    except Exception:
        pass

    now_utc = datetime.now(timezone.utc)
    ts_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_file = datetime.now().strftime("%Y%m%d_%H%M%S")

    s1_pred = str(status_snap.get("s1State") or "unknown")
    gt_s1 = str(payload.get("groundTruthS1") or "").strip() or s1_pred
    raw_sub = str(payload.get("subLabel") or "web_stuck_mark").strip()
    sub_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_sub).strip("_")[:48] or "web_stuck_mark"
    note = str(payload.get("note") or payload.get("correctionInstruction") or "").strip()
    if not note:
        note = f"Web Debug 手動標記卡點 (階段={status_snap.get('activeIntentNode', '-')}, S1={s1_pred}→{gt_s1})"

    button = str(payload.get("button") or "none").strip().lower()
    lx = float(payload.get("lx") or 0.0)
    ly = float(payload.get("ly") or 0.0)
    r2 = float(payload.get("r2") or 0.0)
    l2 = float(payload.get("l2") or 0.0)
    if button == "r2_drive":
        button = "none"
        r2 = max(r2, 0.72)
        l2 = 0.0
    elif button == "l2_brake":
        button = "none"
        r2 = 0.0
        l2 = max(l2, 0.75)

    expected_action, guard_warning = _sanitize_hard_example_payload(
        ground_truth_s1=gt_s1,
        sub_label=sub_slug,
        button=button,
        lx=lx,
        ly=ly,
        r2=r2,
        l2=l2,
        note=note,
    )
    if guard_warning:
        note = f"{note} | {guard_warning}"

    # Extract key S1 probabilities if available
    s1_probs = status_snap.get("s1StateProbs13") or []
    s1_names = status_snap.get("s1StateNames13") or []
    s1_probs_key: Dict[str, float] = {}
    if isinstance(s1_probs, list) and isinstance(s1_names, list) and len(s1_probs) == len(s1_names):
        for nm, pr in zip(s1_names, s1_probs):
            try:
                p_val = float(pr)
                if p_val >= 0.08 or nm in (s1_pred, gt_s1):
                    s1_probs_key[str(nm)] = round(p_val, 4)
            except Exception:
                pass

    act_c = status_snap.get("actCont") or {}
    raw_model_action = {
        "activeKeys": act_c.get("activeKeys") or [],
        "lx": round(float(act_c.get("lx") or 0) / 32767.0, 3),
        "ly": round(float(act_c.get("ly") or 0) / 32767.0, 3),
        "r2": round(float(act_c.get("r2") or 0) / 255.0, 3),
        "l2": round(float(act_c.get("l2") or 0) / 255.0, 3),
        "fsmOverride": str(status_snap.get("fsmOverride") or ""),
    }

    HARD_EXAMPLES_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    frame_filename = f"{ts_file}_web_{sub_slug}.jpg"
    frame_abs_path = HARD_EXAMPLES_FRAMES_DIR / frame_filename
    frame_abs_path.write_bytes(fr.content)

    minimap_vis = payload.get("minimapVisible")
    if minimap_vis is None:
        minimap_vis = gt_s1 not in ("menu", "map", "loading", "cutscene")

    record: Dict[str, Any] = {
        "timestamp": ts_iso,
        "imagePath": f"frames/{frame_filename}",
        "source": "web_debug_manual",
        "verified": True,
        "s1Predicted": s1_pred,
        "s1ProbsKey": s1_probs_key,
        "groundTruthS1": gt_s1,
        "subLabel": sub_slug,
        "minimapVisible": bool(minimap_vis),
        "expectedAction": expected_action,
        "rawVlmAction": str(payload.get("rawVlmAction") or ""),
        "rawModelAction": raw_model_action,
        "workaroundRule": str(payload.get("workaroundRule") or "v3_manual_stuck_tag"),
        "sampleWeight": float(payload.get("sampleWeight") or 6.0),
        "note": note,
        "modelVersion": str(status_snap.get("modelVersion") or "V3-EgoMemory-RoPE"),
        "isV3": bool(status_snap.get("isV3", True)),
        "activeIntentNode": str(payload.get("stageId") or status_snap.get("activeIntentNode") or ""),
        "stageRegressionCount": int(status_snap.get("stageRegressionCount") or 0),
    }

    HARD_EXAMPLES_LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with HARD_EXAMPLES_LABELS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return JSONResponse(
        {
            "ok": True,
            "imagePath": record["imagePath"],
            "frameBytes": len(fr.content),
            "labelsPath": str(HARD_EXAMPLES_LABELS_PATH),
            "guardWarning": guard_warning,
            "record": record,
        },
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/status")
async def api_status_compat() -> JSONResponse:
    async with _cache_lock:
        payload = _build_lite(_cached_raw)
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.post("/api/action")
async def api_action(request: Request) -> Response:
    body = await request.body()
    assert _client is not None
    action_name = ""
    try:
        parsed = json.loads(body.decode("utf-8"))
        action_name = str(parsed.get("action") or "")
    except Exception:
        pass

    # If PS5 AI Studio.app is closed when the user taps Connect / Start AI on Web, auto-launch it hidden in background!
    did_launch = False
    if not _upstream_online or action_name in ("connect", "start_ai", "toggle_ai", "wake_connect"):
        ok, did_launch = await _ensure_upstream_app_running(timeout_sec=10.0)
        if not ok:
            return JSONResponse(
                {"ok": False, "error": "無法自動啟動 PS5 AI Studio.app（Port 8766 無回應）"},
                status_code=502,
            )

    try:
        r = await _client.post(
            f"{UPSTREAM}/api/action",
            content=body,
            headers={"Content-Type": "application/json"},
            timeout=6.0,
        )
        # Ensure live V2.2 preview & web streaming are enabled when auto-launched from Web!
        if did_launch and action_name in ("connect", "start_ai", "toggle_ai"):
            try:
                await _client.post(
                    f"{UPSTREAM}/api/action",
                    json={"action": "set_fsd_hud", "enabled": True},
                    timeout=2.5,
                )
            except Exception:
                pass
        if action_name in ("start_ai", "stop_ai", "start_perception", "stop_perception", "connect", "disconnect"):
            _proxy_cache.pop("v3_status", None)
            try:
                rj = r.json()
                if isinstance(rj, dict):
                    async with _cache_lock:
                        if isinstance(rj.get("aiRunning"), bool):
                            _cached_raw["aiRunning"] = rj["aiRunning"]
                        if isinstance(rj.get("perceptionRunning"), bool):
                            _cached_raw["perceptionRunning"] = rj["perceptionRunning"]
            except Exception:
                pass
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.post("/api/tuning")
async def api_tuning_post(request: Request) -> Response:
    body = await request.body()
    assert _client is not None
    try:
        r = await _client.post(
            f"{UPSTREAM}/api/tuning",
            content=body,
            headers={"Content-Type": "application/json"},
            timeout=5.0,
        )
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)


@app.websocket("/ws/h264")
async def ws_h264(ws: WebSocket) -> None:
    import socket
    from urllib.parse import urlparse

    await ws.accept()
    parsed = urlparse(UPSTREAM)
    up_host = parsed.hostname or "127.0.0.1"
    up_port = parsed.port or 8766
    reader = None
    writer = None
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(up_host, up_port), timeout=3.0)
        sock = writer.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass
        req_bytes = (
            f"GET /api/stream.h264 HTTP/1.1\r\n"
            f"Host: {up_host}:{up_port}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(req_bytes)
        await writer.drain()

        # Read HTTP response headers with zero body buffering
        hdr_buf = bytearray()
        while b"\r\n\r\n" not in hdr_buf:
            chunk = await asyncio.wait_for(reader.read(4096), timeout=3.0)
            if not chunk:
                await ws.close(code=1011)
                return
            hdr_buf.extend(chunk)
            if len(hdr_buf) > 16384:
                await ws.close(code=1011)
                return

        sep_idx = hdr_buf.index(b"\r\n\r\n")
        hdr_text = hdr_buf[:sep_idx].decode("iso-8859-1", errors="replace")
        hdr_lines = hdr_text.split("\r\n")
        if not hdr_lines or " 200 " not in hdr_lines[0]:
            await ws.close(code=1011)
            return

        codec = "avc1.4d4020"
        for line in hdr_lines[1:]:
            if line.lower().startswith("x-h264-codec:"):
                codec = line.split(":", 1)[1].strip() or codec
                break
        await ws.send_text(json.dumps({"codec": codec}))

        buf = bytearray(hdr_buf[sep_idx + 4 :])
        while True:
            off = 0
            n = len(buf)
            while n - off >= 5:
                ln = struct.unpack_from(">I", buf, off + 1)[0]
                if ln == 0 or ln > 4_000_000:
                    return
                if n - off < 5 + ln:
                    break
                payload = bytearray(1 + ln)
                payload[0] = buf[off]
                payload[1:] = buf[off + 5 : off + 5 + ln]
                await ws.send_bytes(bytes(payload))
                off += 5 + ln
            if off > 0:
                del buf[:off]

            # StreamReader.read() returns IMMEDIATELY on the very first kernel TCP packet (0ms batching!)
            chunk = await reader.read(65536)
            if not chunk:
                break
            buf.extend(chunk)
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        if writer is not None:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


@app.get("/api/stream.h264")
async def proxy_h264(request: Request) -> Response:
    assert _client is not None
    req = _client.build_request("GET", f"{UPSTREAM}/api/stream.h264")
    try:
        upstream_resp = await _client.send(req, stream=True)
    except Exception as exc:
        return Response(content=str(exc), status_code=502)

    if upstream_resp.status_code != 200:
        await upstream_resp.aclose()
        return Response(status_code=upstream_resp.status_code)

    codec = upstream_resp.headers.get("X-H264-Codec", "avc1.4d4020")

    async def gen():
        try:
            async for chunk in upstream_resp.aiter_bytes(chunk_size=16384):
                if await request.is_disconnected():
                    break
                if chunk:
                    yield chunk
        finally:
            await upstream_resp.aclose()

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=h264",
        headers={
            "X-H264-Codec": codec,
            "Cache-Control": "no-store, no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Access-Control-Expose-Headers": "X-H264-Codec",
        },
    )


@app.get("/api/stream.mjpg")
async def proxy_mjpg(request: Request) -> Response:
    assert _client is not None
    req = _client.build_request("GET", f"{UPSTREAM}/api/stream.mjpg")
    try:
        upstream_resp = await _client.send(req, stream=True)
    except Exception as exc:
        return Response(content=str(exc), status_code=502)

    if upstream_resp.status_code != 200:
        await upstream_resp.aclose()
        return Response(status_code=upstream_resp.status_code)

    async def gen():
        try:
            async for chunk in upstream_resp.aiter_bytes(chunk_size=16384):
                if await request.is_disconnected():
                    break
                if chunk:
                    yield chunk
        finally:
            await upstream_resp.aclose()

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.get("/api/proof/{filename}")
async def proxy_proof(filename: str, request: Request) -> Response:
    assert _client is not None
    hdrs = {}
    if "range" in request.headers:
        hdrs["Range"] = request.headers["range"]
    r = await _client.get(f"{UPSTREAM}/api/proof/{filename}", headers=hdrs, timeout=15.0)
    out_hdrs = {}
    for k in ("content-range", "accept-ranges", "content-length"):
        if k in r.headers:
            out_hdrs[k] = r.headers[k]
    return Response(content=r.content, status_code=r.status_code, media_type="video/mp4", headers=out_hdrs)


INDEX_HTML = r"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no,viewport-fit=cover">
<title>PS5 AI Studio — 極速串流控制台</title>
<style>
:root{--bg:#090d16;--card:#111827;--bd:#1f2937;--txt:#f3f4f6;--mut:#9ca3af;--acc:#38bdf8;--cyan:#22d3ee;--ok:#22c55e;--warn:#f59e0b;--orange:#f97316;--err:#ef4444;--purple:#a855f7;}
*{box-sizing:border-box;margin:0;padding:0;-webkit-tap-highlight-color:transparent;}
body{background:var(--bg);color:var(--txt);font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","PingFang TC",sans-serif;font-size:13px;line-height:1.4;overflow-x:hidden;}
.wrap{max-width:1480px;margin:0 auto;padding:8px 10px 44px;}
.bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px;background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:7px 10px;margin-bottom:8px;}
.pill{padding:3px 8px;border-radius:999px;background:#1e293b;font-size:11.5px;white-space:nowrap;}
.spacer{flex:1;}
button{background:#1e293b;color:var(--txt);border:1px solid #334155;border-radius:8px;padding:5px 10px;font-size:12px;font-weight:700;cursor:pointer;touch-action:manipulation;}
button:active{transform:scale(.97);}
button.ok{background:#14532d;border-color:#22c55e;color:#dcfce7;}
button.err{background:#7f1d1d;border-color:#ef4444;color:#fee2e2;}
button.on{background:#0c4a6e;border-color:var(--acc);color:#e0f2fe;}
input{background:#0a111f;color:#fff;border:1px solid #334155;border-radius:8px;padding:6px 9px;font-size:12px;min-width:120px;flex:1;}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;}

.hero-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:8px;margin-bottom:8px;align-items:stretch;}
.hero-grid.bev-hidden{grid-template-columns:1fr;}
@media(max-width:860px){.hero-grid{grid-template-columns:1fr;}}
.media-col{display:flex;flex-direction:column;gap:8px;min-width:0;width:100%;}
.hero-bev-col{display:flex;flex-direction:column;min-width:0;width:100%;}
.hero-grid.bev-hidden .hero-bev-col{display:none;}
.hero-bev-box{position:relative;width:100%;aspect-ratio:16/9;max-height:72vh;min-height:260px;background:#060b14;border:1px solid rgba(34,211,238,.45);border-radius:10px;overflow:hidden;display:flex;flex-direction:column;}
.hero-bev-bar{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:4px 8px;background:rgba(10,17,31,.96);border-bottom:1px solid #1e304d;flex-shrink:0;}
.hero-bev-box iframe{width:100%;flex:1;min-height:0;border:0;display:block;background:#060b14;}
.vbox{position:relative;width:100%;aspect-ratio:16/9;max-height:72vh;min-height:260px;background:#020617;border:1px solid var(--bd);border-radius:10px;overflow:hidden;display:flex;align-items:center;justify-content:center;}
.full-card{width:100%;background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:7px 9px;display:flex;flex-direction:column;gap:6px;}
.fc-hd{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;font-size:11.5px;font-weight:800;color:var(--cyan);}
.bev-legend{display:flex;flex-wrap:wrap;align-items:center;gap:5px;}
.bev-pill{display:inline-flex;align-items:center;gap:4px;padding:2px 7px;border-radius:999px;font-family:ui-monospace,monospace;font-size:10px;font-weight:800;border:1px solid #334155;background:#0b1220;color:#e2e8f0;cursor:pointer;user-select:none;}
.bev-pill.off{opacity:.38;filter:grayscale(.7);}
.bev-dot{width:8px;height:8px;border-radius:2px;display:inline-block;flex-shrink:0;}
.depth-full-box{position:relative;width:100%;aspect-ratio:16/9;max-height:62vh;border-radius:8px;background:#040812;border:1px solid #1e293b;overflow:hidden;display:flex;align-items:center;justify-content:center;}
.side-perc{width:100%;background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:8px 10px;display:flex;flex-direction:column;gap:6px;overflow:hidden;}
.sp-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:6px;}
.sp-hd{display:flex;align-items:center;justify-content:space-between;font-size:11.5px;font-weight:800;color:var(--cyan);}
.sp-row{background:#0b1220;border:1px solid #1e293b;border-radius:7px;padding:6px 8px;font-size:11px;display:flex;flex-direction:column;gap:2px;}
.sp-tag{display:inline-block;padding:1px 5px;border-radius:4px;font-family:ui-monospace,monospace;font-size:9.5px;font-weight:900;color:#020617;margin-right:5px;}
.vbox canvas#cVideo,.vbox img#iVideo{width:100%;height:100%;object-fit:contain;display:none;}
.vbox canvas#cFsdHud{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:4;display:none;}
.vbadge{position:absolute;top:8px;left:8px;background:rgba(2,6,23,.72);padding:2px 8px;border-radius:6px;font-size:11px;font-family:ui-monospace,monospace;color:#38bdf8;pointer-events:none;}

/* Always-visible Goal -> Intent Action Chain Strip */
.ac-card{background:linear-gradient(180deg,rgba(16,25,44,.96),rgba(10,16,30,.98));border:1px solid rgba(34,211,238,.36);border-radius:12px;padding:9px 11px;margin-bottom:8px;}
.ac-head{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-bottom:6px;}
.ac-mode{font-size:11px;font-weight:900;padding:2px 8px;border-radius:999px;background:rgba(34,211,238,.18);border:1px solid rgba(34,211,238,.5);color:#67e8f9;}
.ac-goal{font-size:12px;font-weight:800;color:#f8fafc;word-break:break-word;}
.ac-steps{display:flex;flex-wrap:wrap;align-items:center;gap:5px;padding:6px 7px;border-radius:9px;background:#080e1b;border:1px solid #1e2d48;margin-bottom:6px;}
.ac-step{display:inline-flex;flex-direction:column;gap:1px;padding:4px 8px;border-radius:7px;border:1px solid #24344f;background:#0f172a;min-width:92px;max-width:185px;}
.ac-step.done{border-color:rgba(34,211,238,.42);background:rgba(34,211,238,.10);}
.ac-step.active{border-color:#22c55e;background:rgba(34,197,94,.18);box-shadow:0 0 10px -4px #22c55e;}
.ac-step.preempted{border-color:#f97316;background:rgba(249,115,22,.20);box-shadow:0 0 10px -4px #f97316;}
.ac-step-top{display:flex;align-items:center;justify-content:space-between;gap:5px;font-size:11px;font-weight:800;color:#f1f5f9;}
.ac-step.pending .ac-step-top{color:#94a3b8;}
.ac-step-type{font-size:9px;font-family:ui-monospace,monospace;color:#94a3b8;}
.ac-step-det{font-size:10px;color:#cbd5e1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.ac-step.active .ac-step-det{color:#fde047;font-weight:700;}
.ac-step.preempted .ac-step-det{color:#fed7aa;font-weight:700;}
.ac-arrow{color:#475569;font-weight:900;font-size:11px;}
.ac-pipe{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:5px;margin-bottom:6px;}
.ac-stage{display:flex;flex-direction:column;gap:2px;padding:4px 7px;border-radius:7px;background:#0b1324;border:1px solid #1e2d48;min-width:0;}
.ac-stage.on{border-color:var(--stcol,var(--cyan));background:rgba(15,23,42,.95);}
.ac-st-top{display:flex;align-items:center;gap:4px;font-size:9.5px;font-weight:800;color:#94a3b8;}
.ac-stage.on .ac-st-top{color:var(--stcol,var(--cyan));}
.ac-dot{width:6px;height:6px;border-radius:999px;background:#475569;flex-shrink:0;}
.ac-stage.on .ac-dot{background:var(--stcol,var(--cyan));box-shadow:0 0 6px var(--stcol,var(--cyan));}
.ac-st-val{font-size:10.5px;font-family:ui-monospace,monospace;color:#e2e8f0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.ac-flash{display:flex;flex-wrap:wrap;align-items:center;gap:5px;padding:5px 8px;border-radius:8px;background:rgba(249,115,22,.11);border:1px solid rgba(249,115,22,.42);font-size:11px;transition:background .25s;}
.ac-flash.pulse{background:rgba(249,115,22,.30);}

.tabs{
  position:sticky;top:6px;z-index:40;
  display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px;
  background:rgba(13,20,34,.92);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
  border:1px solid #24344f;border-radius:11px;padding:5px;margin-bottom:8px;
  box-shadow:0 6px 18px rgba(0,0,0,.38);
}
.tab{
  display:flex;align-items:center;justify-content:center;gap:5px;
  padding:7px 6px;font-weight:800;font-size:12px;border-radius:8px;
  background:transparent;border:1px solid transparent;color:var(--mut);white-space:nowrap;
}
.tab:hover{color:#e2e8f0;background:rgba(30,41,59,.65);}
.tab.on{background:#0c4a6e;border-color:var(--acc);color:#e0f2fe;}
.tab .tico{font-size:14px;line-height:1;}
.tab .tlbl{line-height:1.1;}
@media(max-width:767px){
  .wrap{padding:6px 7px calc(68px + env(safe-area-inset-bottom));}
  .desk-only{display:none !important;}
  .bar{display:grid;grid-template-columns:1fr 1fr;gap:6px;padding:5px 6px;margin-bottom:6px;}
  .bar button{width:100%;padding:7px 8px;font-size:12.5px;}
  .tabs{
    position:fixed;top:auto;left:0;right:0;bottom:0;z-index:50;
    margin:0;border-radius:0;border:0;border-top:1px solid #24344f;
    background:rgba(9,13,22,.96);gap:3px;
    padding:5px 4px calc(5px + env(safe-area-inset-bottom));
    box-shadow:0 -6px 20px rgba(0,0,0,.5);
  }
  .tab{flex-direction:column;gap:2px;padding:5px 2px;font-size:10px;border-radius:9px;}
  .tab .tico{font-size:15px;}
}
.panel{display:none;background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:10px;}
.panel.active{display:block;}

/* Ultra-Compact Mobile-Ready DualSense Remote Controller (Always Unlocked!) */
.ds-pad{background:linear-gradient(180deg,#121b2e,#0b1220);border:1px solid #263756;border-radius:12px;padding:7px 8px;display:flex;flex-direction:column;gap:6px;user-select:none;-webkit-user-select:none;}
.ds-shoulders{display:grid;grid-template-columns:1fr 1fr 1.4fr 1fr 1fr;gap:5px;align-items:stretch;}
.ds-btn{display:flex;align-items:center;justify-content:center;flex-direction:column;gap:0;padding:5px 4px;font-size:11.5px;font-weight:800;color:#e2e8f0;background:#1a253b;border:1px solid #32466a;border-radius:8px;touch-action:none;cursor:pointer;transition:transform .08s,background .1s,border-color .1s,box-shadow .1s;}
.ds-btn small{font-size:8.5px;font-weight:700;color:#94a3b8;line-height:1;}
.ds-btn.trig{border-radius:9px 9px 5px 5px;background:#1e293b;}
.ds-btn.touchpad{background:linear-gradient(180deg,#1b2842,#121c30);border:1.5px solid #3b527a;font-size:10px;letter-spacing:.3px;}
.ds-btn.holding{background:#2563eb;border-color:var(--cyan);color:#fff;box-shadow:0 0 10px rgba(34,211,238,.55);transform:scale(.95);}
.ds-btn.live-on:not(.holding){background:rgba(34,197,94,.28);border-color:#4ade80;box-shadow:0 0 8px rgba(74,222,128,.45);}
.ds-main{display:grid;grid-template-columns:minmax(0,1fr) minmax(92px,.72fr) minmax(0,1fr);gap:6px;align-items:center;}
.ds-dpad,.ds-face{display:grid;grid-template-columns:repeat(3,1fr);grid-template-rows:repeat(3,32px);gap:3px;max-width:136px;width:100%;margin:0 auto;}
.ds-dpad .ds-btn{padding:0;font-size:13px;border-radius:7px;}
.ds-face .ds-btn{padding:0;font-size:14.5px;border-radius:999px;}
.ds-dpad-mid{background:#0f172a;border:1px solid #1e2d48;border-radius:7px;display:flex;align-items:center;justify-content:center;font-size:8px;color:#475569;font-weight:800;}
.ds-center-col{display:flex;flex-direction:column;gap:4px;align-items:stretch;}
.ds-sys-row{display:grid;grid-template-columns:1fr 1fr;gap:4px;}
.ds-btn.ps-home{border-radius:999px;padding:4px 6px;font-size:10.5px;background:#17223a;border-color:#60a5fa;color:#93c5fd;}
.ds-sticks{display:grid;grid-template-columns:1fr 1fr;gap:8px;padding-top:4px;border-top:1px dashed #243554;}
.ds-stick-wrap{display:flex;align-items:center;justify-content:center;gap:8px;}
.ds-stick-zone{width:82px;height:82px;border-radius:999px;position:relative;background:radial-gradient(circle,#17233b 0%,#0b1220 75%);border:2px solid #32466a;touch-action:none;cursor:grab;box-shadow:inset 0 0 14px rgba(0,0,0,.6);flex-shrink:0;}
.ds-stick-zone.active{border-color:var(--cyan);box-shadow:0 0 10px rgba(34,211,238,.35),inset 0 0 14px rgba(0,0,0,.6);}
.ds-stick-ch,.ds-stick-cv{position:absolute;background:rgba(148,163,184,.16);pointer-events:none;}
.ds-stick-ch{left:8px;right:8px;top:50%;height:1px;}
.ds-stick-cv{top:8px;bottom:8px;left:50%;width:1px;}
.ds-stick-knob{position:absolute;left:50%;top:50%;width:32px;height:32px;margin:-16px 0 0 -16px;border-radius:999px;pointer-events:none;background:radial-gradient(circle at 35% 30%,#475569,#1e293b);border:2px solid #94a3b8;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:900;color:#f8fafc;box-shadow:0 3px 8px rgba(0,0,0,.55);}
.ds-stick-zone.active .ds-stick-knob{border-color:var(--cyan);background:radial-gradient(circle at 35% 30%,#2563eb,#1e3a8a);}
.ds-stick-bar{display:flex;flex-direction:column;align-items:center;gap:3px;}
@media(max-width:640px){
  .ds-shoulders{grid-template-columns:1fr 1fr 1.2fr 1fr 1fr;gap:3px;}
  .ds-btn small{display:none;}
  .ds-stick-zone{width:76px;height:76px;}
  .ds-stick-knob{width:28px;height:28px;margin:-14px 0 0 -14px;}
  .ds-dpad,.ds-face{grid-template-rows:repeat(3,30px);}
}

/* Compact Glowing Decision Tree Tiles (with Live FPS + Count) */
.dt-stage{background:#0b1220;border:1px solid #1e2d48;border-radius:9px;padding:6px 8px;margin-bottom:6px;}
.dt-shd{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:5px;font-size:10.5px;font-weight:800;}
.dt-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(138px,1fr));gap:5px;}
@media(max-width:560px){.dt-grid{grid-template-columns:repeat(2,minmax(0,1fr));}}
.dt-tile{position:relative;background:#0e172a;border:1px solid #1e293b;border-radius:8px;padding:5px 7px;cursor:pointer;transition:border-color .14s,box-shadow .14s,opacity .14s;opacity:.52;}
.dt-tile.on{opacity:1;border-color:var(--ntint,#22d3ee);background:linear-gradient(180deg,rgba(18,32,56,.96),rgba(11,18,32,.98));box-shadow:0 0 12px -4px var(--ntint,#22d3ee),inset 0 0 0 1px rgba(255,255,255,.04);}
.dt-tile.sel{box-shadow:0 0 0 2px #fde047;}
.dt-top{display:flex;align-items:center;gap:4px;font-size:11px;font-weight:800;color:#f1f5f9;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.dt-led{width:7px;height:7px;border-radius:999px;background:#334155;flex-shrink:0;}
.dt-tile.on .dt-led{background:var(--ntint,#4ade80);box-shadow:0 0 7px var(--ntint,#4ade80);}
.dt-metrics{display:flex;align-items:center;justify-content:space-between;gap:4px;margin-top:3px;font-family:ui-monospace,monospace;font-size:9.5px;}
.dt-fps{padding:1px 5px;border-radius:4px;background:#070c17;color:#64748b;font-weight:800;}
.dt-tile.on .dt-fps{background:rgba(34,197,94,.18);color:#4ade80;}
.dt-cnt{color:#94a3b8;}
.dt-st{font-family:ui-monospace,monospace;font-size:9.5px;color:#cbd5e1;margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
  .ds-main{grid-template-columns:1fr 1fr;}
  .ds-center-col{grid-column:1 / -1;order:3;}
  .ds-stick-zone{width:104px;height:104px;}
}

/* Vertical Top->Bottom Decision Tree with SVG Flow Wires */
.tree-vp{position:relative;background:#080d18 radial-gradient(rgba(255,255,255,.045) 1px,transparent 1px);background-size:20px 20px;border:1px solid #1d2b44;border-radius:12px;padding:12px 10px;}
#gwTreeSvg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:1;overflow:visible;}
@keyframes vflow{from{stroke-dashoffset:24;}to{stroke-dashoffset:0;}}
.wpath{fill:none;stroke-linecap:round;transition:opacity .2s;}
.wpath.active{stroke-dasharray:6 6;animation:vflow .85s linear infinite;}
.tree-vflow{position:relative;z-index:2;display:flex;flex-direction:column;gap:0;width:100%;}
.sband{background:rgba(12,19,34,.84);border:1px solid rgba(51,65,85,.52);border-left:3.5px solid var(--stint,var(--cyan));border-radius:11px;padding:9px 10px 11px;display:flex;flex-direction:column;gap:8px;}
.shead{display:flex;align-items:center;gap:6px;padding-bottom:5px;border-bottom:1px solid rgba(51,65,85,.42);}
.sidx{font-size:10px;font-weight:900;padding:2px 6px;border-radius:5px;font-family:ui-monospace,monospace;color:#06101c;background:var(--stint,var(--cyan));}
.sname{font-size:12.5px;font-weight:800;}
.scnt{font-size:10px;font-weight:800;padding:1.5px 6px;border-radius:999px;font-family:ui-monospace,monospace;background:#1b263b;color:#94a3b8;margin-left:auto;}
.scnt.on{background:rgba(34,211,238,.16);color:var(--stint,var(--cyan));}
.sconn{height:28px;display:flex;align-items:center;justify-content:center;pointer-events:none;position:relative;z-index:2;}
.sconn-pill{padding:2px 9px;border-radius:999px;background:rgba(11,18,32,.92);border:1px solid rgba(51,65,85,.65);font-size:10px;font-weight:700;color:#94a3b8;}
.sconn-pill.on{border-color:var(--ctint,var(--cyan));color:#e2e8f0;}
.sgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:9px;width:100%;}
.tnode{position:relative;background:#101829;border:1px solid #22304a;border-radius:9px;padding:8px 9px;cursor:pointer;opacity:.52;transition:border-color .15s,opacity .15s,transform .1s;}
.tnode:hover{opacity:.96;border-color:#475569;transform:translateY(-1px);}
.tnode.on{opacity:1;border-color:var(--ntint,var(--ok));background:linear-gradient(180deg,rgba(255,255,255,.04),rgba(16,24,41,.98));box-shadow:0 0 12px -4px var(--ntint,var(--ok));}
.tnode.sel{outline:2px solid #fff;outline-offset:1px;opacity:1;}
.tport{position:absolute;left:50%;transform:translateX(-50%);width:7px;height:7px;border-radius:999px;background:#1e293b;border:1.5px solid #475569;pointer-events:none;}
.tport.in{top:-4px;}.tport.out{bottom:-4px;}
.tnode.on .tport{background:var(--ntint,var(--ok));border-color:#080d18;}
.tcode{font-family:ui-monospace,monospace;font-size:9.5px;font-weight:900;padding:1px 4.5px;border-radius:4px;background:#1e293b;color:var(--ntint,var(--cyan));margin-right:4px;}
.tree-vp.compact .tnode{padding:5px 7px;}
.tree-vp.compact .tsum{display:none;}
.tree-vp.compact .sconn{height:20px;}
@media(max-width:640px){
  .sgrid{grid-template-columns:1fr;}
  .tree-vp.compact .sgrid{grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;}
}

/* Fixed-Height 3-Box Node Inspector */
.insp{margin-top:10px;background:#0b1220;border:1px solid var(--cyan);border-radius:11px;padding:9px 11px;display:none;}
.insp.open{display:block;}
.insp-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-top:7px;}
@media(max-width:760px){.insp-grid{grid-template-columns:1fr;}}
.insp-box{background:#111a2d;border:1px solid #22304a;border-radius:8px;padding:7px 9px;height:112px;display:flex;flex-direction:column;overflow:hidden;}
.insp-lbl{font-size:10px;font-weight:800;color:var(--cyan);margin-bottom:3px;flex-shrink:0;}
.insp-sc{flex:1;min-height:0;overflow-y:auto;font-size:11px;line-height:1.45;word-break:break-word;}
.npill{display:inline-flex;align-items:center;gap:4px;margin:2px 4px 2px 0;padding:2.5px 6px;border-radius:6px;border:1px solid #2e4060;background:#0a1222;color:#cbd5e1;font-size:10.5px;font-weight:700;cursor:pointer;}
.npill.on{border-color:var(--cyan);background:rgba(34,211,238,.12);color:#fff;}

/* Causal Intent Trace */
.it-card{background:rgba(15,23,42,.75);border:1px solid rgba(56,189,248,.35);border-radius:9px;padding:7px 9px;margin-bottom:6px;font-size:11px;}
.it-card.hb{border-color:rgba(148,163,184,.22);opacity:.78;}
.it-card.s005{border-color:rgba(249,115,22,.62);}

/* 4-Track XPU Stacked 60f Workload & Dynamic Memory Composition */
.stk-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:9px;margin-bottom:10px;}
.stk-card{background:#0b1220;border:1px solid #1e2d48;border-radius:10px;padding:9px 10px;}
.stk-hd{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:7px;font-size:12px;font-weight:800;}
.stk-row{display:flex;align-items:center;gap:6px;margin-bottom:5px;}
.stk-row:last-child{margin-bottom:0;}
.stk-wlbl{width:24px;font-size:10px;font-weight:800;color:var(--mut);flex-shrink:0;}
.stk-bar{flex:1;height:18px;background:#131d31;border:1px solid #22304a;border-radius:5px;overflow:hidden;display:flex;gap:1px;position:relative;}
.stk-seg{height:100%;display:flex;align-items:center;padding:0 4px;font-size:9.5px;font-weight:800;color:#06101c;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;cursor:pointer;transition:opacity .15s;}
.stk-seg:hover{opacity:1;filter:brightness(1.12);}
.stk-pct{width:44px;text-align:right;font-size:10.5px;font-weight:800;flex-shrink:0;}
.mem-card{background:#0b1220;border:1px solid rgba(251,146,60,.4);border-radius:10px;padding:9px 11px;margin-bottom:10px;}
.mem-bar{width:100%;height:24px;background:#131d31;border:1px solid #263756;border-radius:6px;overflow:hidden;display:flex;gap:1.5px;margin:6px 0;}
.mem-legend{display:flex;flex-wrap:wrap;gap:8px;font-size:10.5px;color:#cbd5e1;}
.mem-dot{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:4px;vertical-align:middle;}
.xpu-tbl{width:100%;border-collapse:collapse;font-size:11px;margin-top:8px;}
.xpu-tbl th,.xpu-tbl td{padding:5px 6px;border-bottom:1px solid #1e293b;text-align:left;}
.xpu-tbl th{color:var(--mut);font-size:10px;font-weight:800;}
.lane-tag{display:inline-block;padding:1px 5px;border-radius:4px;font-family:ui-monospace,monospace;font-size:9.5px;font-weight:900;color:#06101c;}

.hist{border-bottom:1px solid var(--bd);padding:7px 0;}
.hist:last-child{border-bottom:none;}
video{width:100%;max-width:420px;border-radius:8px;margin-top:6px;background:#000;}

/* Unified All-Models Visual Dashboard (Tab 1) */
.m-head{display:flex;flex-wrap:wrap;align-items:center;gap:6px;background:linear-gradient(180deg,#121c31,#0b1220);border:1px solid rgba(56,189,248,.30);border-radius:10px;padding:7px 10px;}
.m-grid3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;}
@media(max-width:600px){.m-grid3{grid-template-columns:1fr;}}
.m-card{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:8px 10px;display:flex;flex-direction:column;gap:6px;min-width:0;}
.m-ctitle{display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:11.5px;font-weight:800;color:var(--cyan);}
.m-imgbox{position:relative;width:100%;aspect-ratio:16/10;border-radius:8px;background:#050914;border:1px solid #1e293b;overflow:hidden;display:flex;align-items:center;justify-content:center;}
.m-imgbox img,.m-imgbox canvas{width:100%;height:100%;object-fit:contain;display:block;}
.m-ph{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-family:ui-monospace,monospace;font-size:10.5px;color:#64748b;text-align:center;padding:8px;}
.m-bars{display:flex;flex-direction:column;gap:4px;}
.m-brow{display:grid;grid-template-columns:58px 1fr 40px;align-items:center;gap:6px;font-family:ui-monospace,monospace;font-size:10.5px;}
.m-btrack{height:8px;border-radius:999px;background:#0a111f;border:1px solid #1e293b;overflow:hidden;}
.m-bfill{height:100%;border-radius:999px;transition:width .16s ease;}
.sem-leg{display:flex;flex-wrap:wrap;gap:5px;font-size:9.5px;color:#cbd5e1;font-family:ui-monospace,monospace;}
.sem-chip{display:inline-flex;align-items:center;gap:3px;padding:1px 5px;border-radius:4px;background:#0b1220;border:1px solid #1e293b;}
.sem-sw{width:7px;height:7px;border-radius:2px;display:inline-block;}
.s1-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(122px,1fr));gap:5px;}
.s1-cell{background:#0b1220;border:1px solid #1e293b;border-radius:7px;padding:5px 7px;display:flex;flex-direction:column;gap:3px;transition:border-color .15s,background .15s;}
.s1-cell.on{border-color:#22c55e;background:rgba(34,197,94,.14);}
.s1-cell.warn{border-color:#f97316;background:rgba(249,115,22,.16);}
.s1-top{display:flex;justify-content:space-between;align-items:center;font-size:10.5px;font-weight:700;}
.s0-split{display:grid;grid-template-columns:1fr;gap:8px;}
@media(max-width:760px){.s0-split{grid-template-columns:1fr;}}
.stick-pair{display:flex;align-items:center;justify-content:space-around;gap:8px;padding:4px 0;}
.stick-scope{position:relative;width:68px;height:68px;border-radius:999px;background:#070c17;border:1.5px solid #334155;}
.stick-scope::before{content:'';position:absolute;left:50%;top:4px;bottom:4px;width:1px;background:#1e293b;}
.stick-scope::after{content:'';position:absolute;top:50%;left:4px;right:4px;height:1px;background:#1e293b;}
.stick-dot{position:absolute;left:50%;top:50%;width:12px;height:12px;border-radius:999px;background:#22d3ee;box-shadow:0 0 8px #22d3ee;transform:translate(-50%,-50%);transition:left .08s,top .08s;}
.btn10-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:4px;}
.btn10-cell{background:#0b1220;border:1px solid #1e293b;border-radius:6px;padding:3px 4px;text-align:center;font-family:ui-monospace,monospace;font-size:9.5px;}
.btn10-cell.on{border-color:#4ade80;background:rgba(74,222,128,.18);color:#dcfce7;font-weight:800;}
.s2-strip{display:flex;flex-wrap:wrap;align-items:center;gap:5px;}
.s2-node{padding:4px 8px;border-radius:7px;background:#0b1220;border:1px solid #1e293b;font-size:11px;color:#94a3b8;font-weight:700;}
.s2-node.done{border-color:rgba(34,211,238,.45);color:#67e8f9;background:rgba(34,211,238,.10);}
.s2-node.active{border-color:#22c55e;color:#dcfce7;background:rgba(34,197,94,.20);box-shadow:0 0 10px -4px #22c55e;}
.v3-bar-row{display:flex;flex-wrap:wrap;align-items:center;gap:6px;}
.v3-stage6-wrap{display:flex;flex-direction:column;gap:6px;}
.v3-stage6-track{height:8px;border-radius:999px;background:#0a111f;border:1px solid #1e2d48;overflow:hidden;}
.v3-stage6-fill{height:100%;border-radius:999px;background:linear-gradient(90deg,#22d3ee,#22c55e);transition:width .25s ease;}
.v3-stage6-grid{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:5px;}
@media(max-width:760px){.v3-stage6-grid{grid-template-columns:repeat(3,minmax(0,1fr));}}
.v3-st6{background:#0a111f;border:1px solid #1e293b;border-radius:7px;padding:5px 6px;display:flex;flex-direction:column;gap:2px;font-size:10.5px;color:#94a3b8;}
.v3-st6.done{border-color:rgba(34,211,238,.55);background:rgba(34,211,238,.12);color:#67e8f9;}
.v3-st6.active{border-color:#22c55e;background:rgba(34,197,94,.20);color:#dcfce7;box-shadow:0 0 10px -4px #22c55e;}
.v3-st6-idx{font-family:ui-monospace,monospace;font-size:9.5px;font-weight:900;opacity:.85;}
.v3-st6-name{font-weight:800;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.v3-ctrl-btn{padding:4px 9px;font-size:11px;border-radius:7px;border:1px solid #334155;background:#0f172a;color:#cbd5e1;font-weight:800;}
.v3-ctrl-btn.on{background:#0c4a6e;border-color:#38bdf8;color:#e0f2fe;}
.v3-ctrl-btn.rec-on{background:#7f1d1d;border-color:#ef4444;color:#fee2e2;box-shadow:0 0 10px -3px #ef4444;}
.v3-ctrl-btn.tag-btn{background:#581c87;border-color:#c084fc;color:#f3e8ff;}
select.v3-sel{background:#0a111f;color:#f8fafc;border:1px solid #334155;border-radius:7px;padding:4px 7px;font-size:11.5px;font-weight:700;}
.xpu-mstrip{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-bottom:8px;padding:7px 9px;border-radius:9px;background:#0b1324;border:1px solid #1e2d48;}
.xpu-mchip{display:inline-flex;align-items:center;gap:5px;padding:3px 8px;border-radius:999px;background:#111c33;border:1px solid #2a3d60;font-family:ui-monospace,monospace;font-size:10.5px;color:#e2e8f0;}
.s1s0-grid{display:grid;grid-template-columns:minmax(220px,0.9fr) minmax(300px,1.35fr);gap:8px;}
@media(max-width:760px){.s1s0-grid{grid-template-columns:1fr;}}
.s1-top3-col{display:flex;flex-direction:column;gap:6px;flex:1;justify-content:center;}
.s1-t3-row{background:#0b1220;border:1px solid #1e293b;border-radius:8px;padding:7px 9px;display:flex;flex-direction:column;gap:4px;}
.s1-t3-row.rank1{border-color:#22c55e;background:rgba(34,197,94,.14);box-shadow:0 0 12px -5px #22c55e;}
.s1-t3-row.warn{border-color:#f97316;background:rgba(249,115,22,.16);}
.s1-t3-hd{display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:12px;font-weight:800;}
.perc-bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px;padding:6px 9px;border-radius:9px;background:#0b1220;border:1px solid rgba(56,189,248,.28);}
.ov-chip{padding:2px 7px;border-radius:6px;font-size:10.5px;font-weight:800;border:1px solid #334155;background:#0f172a;color:#94a3b8;cursor:pointer;}
.ov-chip.on{border-color:#38bdf8;background:#0c4a6e;color:#e0f2fe;}
.rm-card{background:linear-gradient(180deg,#0f192e,#0a111f);border:1px solid rgba(34,211,238,.32);border-radius:11px;padding:9px 10px;margin-bottom:8px;display:flex;flex-direction:column;gap:8px;}
.rm-self{display:flex;flex-wrap:wrap;align-items:center;gap:6px;padding:6px 8px;border-radius:8px;background:#070d1a;border:1px solid #1e2d48;font-size:11px;}
.rm-grid{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:6px;}
@media(max-width:780px){.rm-grid{grid-template-columns:repeat(3,minmax(0,1fr));}}
.rm-step{position:relative;background:#0b1220;border:1px solid #1e293b;border-radius:8px;padding:6px 7px;display:flex;flex-direction:column;gap:3px;transition:border-color .18s,box-shadow .18s;}
.rm-step.done{border-color:rgba(34,211,238,.55);background:rgba(34,211,238,.10);color:#67e8f9;}
.rm-step.active{border-color:#22c55e;background:rgba(34,197,94,.20);color:#dcfce7;box-shadow:0 0 14px -4px #22c55e;}
.rm-step-top{display:flex;align-items:center;justify-content:space-between;font-family:ui-monospace,monospace;font-size:9.5px;font-weight:900;}
.rm-step-name{font-size:11px;font-weight:800;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.rm-step-key{font-family:ui-monospace,monospace;font-size:9px;color:#94a3b8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.lamp-sec{background:#0b1220;border:1px solid #1e2d48;border-radius:10px;padding:8px 9px;margin-bottom:8px;}
.lamp-hd{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;margin-bottom:6px;font-size:11.5px;font-weight:800;}
.lamp-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:6px;}
.lamp-card{background:#0e172a;border:1px solid #1e293b;border-radius:8px;padding:6px 8px;display:flex;flex-direction:column;gap:3px;opacity:.62;transition:all .15s;}
.lamp-card.armed{opacity:.82;border-color:#2c4166;}
.lamp-card.lit{opacity:1;border-color:#22c55e;background:rgba(34,197,94,.16);box-shadow:0 0 12px -4px #22c55e;}
.lamp-card.trig{opacity:1;border-color:#f97316;background:rgba(249,115,22,.18);box-shadow:0 0 12px -4px #f97316;}
.lamp-card.danger{opacity:1;border-color:#ef4444;background:rgba(239,68,68,.20);box-shadow:0 0 12px -4px #ef4444;}
.lamp-top{display:flex;align-items:center;gap:5px;font-size:11px;font-weight:800;color:#f1f5f9;}
.lamp-dot{width:8px;height:8px;border-radius:999px;background:#334155;flex-shrink:0;}
.lamp-card.armed .lamp-dot{background:#38bdf8;}
.lamp-card.lit .lamp-dot{background:#4ade80;box-shadow:0 0 8px #4ade80;}
.lamp-card.trig .lamp-dot{background:#fb923c;box-shadow:0 0 8px #fb923c;}
.lamp-card.danger .lamp-dot{background:#ef4444;box-shadow:0 0 8px #ef4444;}
.lamp-sub{font-family:ui-monospace,monospace;font-size:9.5px;color:#cbd5e1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.adv-det{border-top:1px dashed #243554;padding-top:4px;}
.adv-det summary{cursor:pointer;font-size:10.5px;color:#94a3b8;font-weight:800;list-style:none;display:flex;align-items:center;gap:5px;user-select:none;}
.adv-det summary::-webkit-details-marker{display:none;}

/* Always-Visible xPU Live Strip (Default ON) & Live Agent Lease Board */
.xpu-live-bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px;background:linear-gradient(90deg,rgba(13,22,40,.96),rgba(10,16,30,.96));border:1px solid rgba(34,211,238,.34);border-radius:10px;padding:6px 9px;margin-bottom:6px;}
.xpu-live-bar.paused{opacity:.62;border-color:#263756;}
.xpu-title-chip{display:inline-flex;align-items:center;gap:4px;font-size:11px;font-weight:900;color:#67e8f9;cursor:pointer;white-space:nowrap;}
.xpu-stat-pill{display:inline-flex;align-items:center;gap:5px;padding:2.5px 8px;border-radius:7px;background:#09101f;border:1px solid #1e2d48;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:10.5px;color:#e2e8f0;white-space:nowrap;cursor:pointer;}
.xpu-stat-pill:hover{border-color:#38bdf8;}
.xpu-mini-bar{width:34px;height:6px;border-radius:999px;background:#131d31;overflow:hidden;display:inline-block;}
.xpu-mini-fill{height:100%;border-radius:999px;transition:width .2s ease;}
.lease-live-bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px;background:linear-gradient(90deg,rgba(12,24,38,.96),rgba(9,16,28,.96));border:1px solid rgba(52,211,153,.36);border-radius:10px;padding:6px 10px;margin-bottom:7px;font-size:11px;}
.lease-live-bar.idle{border-color:#243554;}
.lease-holder-pill{display:inline-flex;align-items:center;gap:5px;padding:2.5px 9px;border-radius:7px;background:#071512;border:1px solid rgba(34,197,94,.52);font-family:ui-monospace,monospace;font-size:10.5px;font-weight:800;color:#86efac;}
.lease-holder-pill.idle{background:#09101f;border-color:#1e2d48;color:#94a3b8;font-weight:700;}
.lease-queue-pill{display:inline-flex;align-items:center;gap:5px;padding:2.5px 8px;border-radius:7px;background:#0b1220;border:1px solid #263756;font-family:ui-monospace,monospace;font-size:10.5px;color:#fde047;}
.why-banner{background:linear-gradient(135deg,rgba(14,30,52,.96),rgba(9,17,31,.98));border:1px solid rgba(56,189,248,.48);border-left:4px solid #22d3ee;border-radius:10px;padding:8px 11px;display:flex;flex-direction:column;gap:4px;}
.why-hd{display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-size:11px;font-weight:900;color:#67e8f9;}
.why-main{font-size:12.5px;font-weight:800;color:#f8fafc;line-height:1.45;word-break:break-word;}
.why-sub{font-family:ui-monospace,monospace;font-size:10px;color:#94a3b8;display:flex;flex-wrap:wrap;align-items:center;gap:6px;}

/* 1-Minute 1 Hz CPU-Style Live Expected-Score Sparkline Card */
.vitality-card{background:linear-gradient(180deg,#0f182c,#09101f);border:1px solid rgba(34,197,94,.42);border-radius:10px;padding:9px 11px;display:flex;flex-direction:column;gap:7px;transition:border-color .25s ease;}
.vitality-hd{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;}
.vitality-title-col{display:flex;flex-direction:column;gap:4px;min-width:170px;}
.vitality-title-row{display:flex;align-items:center;gap:6px;flex-wrap:wrap;}
.vitality-reason{display:inline-flex;align-items:center;gap:4px;width:fit-content;padding:2px 8px;border-radius:999px;font-size:10.5px;font-weight:800;color:#f8fafc;background:rgba(34,197,94,.16);border:1px solid rgba(34,197,94,.52);}
.vitality-metrics{display:flex;align-items:center;gap:8px;margin-left:auto;}
.vitality-slope-col{display:flex;flex-direction:column;align-items:flex-end;gap:1px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;}
.vitality-score-badge{display:inline-flex;align-items:baseline;gap:2px;padding:3px 9px;border-radius:8px;background:rgba(34,197,94,.14);border:1.2px solid rgba(34,197,94,.62);font-family:ui-monospace,SFMono-Regular,Menlo,monospace;}
.vitality-score-num{font-size:22px;font-weight:900;line-height:1.05;font-variant-numeric:tabular-nums;color:#22c55e;}
.vitality-plot-frame{display:grid;grid-template-columns:26px 1fr;gap:4px;align-items:stretch;background:#060a14;border:1px solid #1b2842;border-radius:8px;padding:7px 8px 6px 4px;}
.vitality-yaxis{position:relative;height:90px;font-family:ui-monospace,monospace;font-size:9px;font-weight:800;color:#64748b;user-select:none;}
.vitality-yaxis span{position:absolute;right:2px;transform:translateY(-50%);line-height:1;}
.vitality-svg-box{position:relative;height:90px;width:100%;}
.vitality-svg{width:100%;height:90px;display:block;overflow:visible;}
.vitality-now-dot{position:absolute;right:0;top:50%;width:8px;height:8px;border-radius:999px;background:#fff;border:2px solid #22c55e;box-shadow:0 0 0 4px rgba(34,197,94,.30);transform:translate(50%,-50%);pointer-events:none;transition:top .18s ease,border-color .2s ease,box-shadow .2s ease;}
.vitality-xaxis{display:flex;justify-content:space-between;padding-left:30px;padding-right:4px;font-family:ui-monospace,monospace;font-size:9px;font-weight:700;color:#64748b;margin-top:-3px;}
.vitality-foot{display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-family:ui-monospace,monospace;font-size:10px;}
@keyframes vitalityPulse{0%,100%{box-shadow:0 0 0 0 rgba(239,68,68,.55);opacity:1;}50%{box-shadow:0 0 12px 2px rgba(239,68,68,.75);opacity:.82;}}
.vitality-surv-pill{display:none;align-items:center;gap:5px;margin-left:auto;padding:2.5px 9px;border-radius:999px;background:rgba(239,68,68,.28);border:1px solid #ef4444;color:#fff;font-size:10.5px;font-weight:900;animation:vitalityPulse 1.5s ease-in-out infinite;}
.vitality-alert{display:none;align-items:center;gap:7px;padding:6px 9px;border-radius:7px;background:rgba(127,29,29,.45);border:1px solid rgba(239,68,68,.78);color:#fecaca;font-size:10.5px;font-weight:800;}
.cvmatch-row{display:flex;flex-wrap:wrap;align-items:center;gap:6px;background:#070c17;border:1px solid #1e293b;border-radius:7px;padding:5px 8px;min-height:28px;}
.cvmatch-row.hit{border-color:rgba(34,197,94,.65);background:rgba(6,40,25,.42);}
.cvmatch-badge{padding:1.5px 7px;border-radius:999px;font-family:ui-monospace,monospace;font-size:9.5px;font-weight:900;border:1px solid #334155;background:#0f172a;color:#94a3b8;}
.cvmatch-badge.hit{border-color:#22c55e;background:rgba(34,197,94,.22);color:#86efac;}
.sync-pill{display:inline-flex;align-items:center;gap:3px;padding:1.5px 7px;border-radius:999px;font-family:ui-monospace,monospace;font-size:9.5px;font-weight:800;border:1px solid #334155;background:#0b1220;color:#cbd5e1;}

/* Tab 1 SF Decision Intent Chain & 9-Bin 3-in-1 Corridor Cockpit Card */
.sf-intent-card{background:linear-gradient(180deg,#10192d,#0a111f);border:1px solid rgba(56,189,248,.38);border-radius:10px;padding:8px 10px;display:flex;flex-direction:column;gap:7px;}
.sf-row{display:flex;flex-wrap:wrap;align-items:center;gap:5px;}
.sf-stack-chip{display:inline-flex;align-items:center;gap:4px;padding:2.5px 8px;border-radius:6px;font-family:ui-monospace,monospace;font-size:10.5px;font-weight:800;background:rgba(167,139,250,.18);border:1px solid rgba(167,139,250,.55);color:#e9d5ff;}
.sf-stack-chip.leaf{background:rgba(34,197,94,.20);border-color:#22c55e;color:#dcfce7;box-shadow:0 0 8px -2px rgba(34,197,94,.6);}
.sf-k6-pill{display:inline-flex;align-items:center;gap:3px;padding:1.5px 6px;border-radius:5px;font-family:ui-monospace,monospace;font-size:10px;font-weight:800;background:rgba(34,197,94,.16);border:1px solid rgba(34,197,94,.5);color:#86efac;}
.sf-preset-btn{padding:3px 8px;font-size:10.5px;border-radius:6px;border:1px solid #334155;background:#0d1526;color:#cbd5e1;font-weight:800;cursor:pointer;}
.sf-preset-btn.on{background:rgba(168,85,247,.25);border-color:#c084fc;color:#f3e8ff;box-shadow:0 0 8px -2px #a855f7;}
.sf-corridor-grid{display:grid;grid-template-columns:minmax(220px,1.15fr) minmax(200px,1fr);gap:8px;align-items:stretch;}
@media(max-width:760px){.sf-corridor-grid{grid-template-columns:1fr;}}
.corr9-wrap{background:#070c17;border:1px solid #1e2d48;border-radius:8px;padding:6px 8px;display:flex;flex-direction:column;gap:4px;}
.corr9-gps{position:relative;height:14px;background:#0c1424;border:1px solid #1e293b;border-radius:4px;}
.corr9-gps-mid{position:absolute;left:50%;top:1px;bottom:1px;width:1px;background:rgba(148,163,184,.35);}
.corr9-gps-pin{position:absolute;top:1px;transform:translateX(-50%);font-family:ui-monospace,monospace;font-size:9.5px;line-height:11px;font-weight:900;white-space:nowrap;}
.corr9-bins{position:relative;display:grid;grid-template-columns:repeat(9,1fr);gap:4px;height:52px;align-items:end;padding:3px 4px 1px;background:#090f1d;border:1px solid #1a263d;border-radius:5px;}
.corr9-thr{position:absolute;left:3px;right:3px;height:1px;border-top:1px dashed rgba(248,113,113,.78);pointer-events:none;z-index:2;}
.corr9-col{height:100%;display:flex;align-items:flex-end;gap:1px;}
.corr9-d{flex:1;min-height:2px;border-radius:2px 2px 0 0;transition:height .14s ease;}
.corr9-r{width:42%;min-height:2px;border-radius:2px 2px 0 0;background:rgba(56,189,248,.85);transition:height .14s ease;}

/* Tab 2 Live Interactive SF/GF Call Graph (Container-Responsive 3-Mode Layout & Smooth Drag-Pan) */
.wrap.wide-tree{max-width:1760px;}
.cg-sec{background:#0b1220;border:1px solid rgba(56,189,248,.38);border-radius:11px;padding:10px 12px;margin-bottom:8px;display:flex;flex-direction:column;gap:8px;}
.cg-sec.fullscreen-overlay{position:fixed;inset:0;z-index:9999;margin:0;border-radius:0;border:none;background:#060a12;padding:12px 14px;height:100vh;width:100vw;overflow:hidden;}
.cg-svg-wrap{position:relative;width:100%;min-height:700px;height:76vh;background:#070b14 radial-gradient(rgba(56,189,248,.07) 1px,transparent 1px);background-size:24px 24px;border:1px solid #1e2d48;border-radius:9px;overflow:hidden;cursor:grab;touch-action:none;}
.cg-svg-wrap.dragging{cursor:grabbing;}
.cg-sec.fullscreen-overlay .cg-svg-wrap{flex:1;min-height:0;height:auto;}
#webCallGraphSvg{width:100%;height:100%;display:block;user-select:none;}
.wcg-layout-bar{display:inline-flex;flex-wrap:wrap;align-items:center;gap:4px;background:#070c17;border:1px solid #263756;padding:3px;border-radius:8px;}
.wcg-lbtn{padding:4px 9px;font-size:11px;font-weight:800;border-radius:6px;border:1px solid transparent;background:transparent;color:#94a3b8;cursor:pointer;transition:all .14s ease;white-space:nowrap;}
.wcg-lbtn:hover{color:#e2e8f0;background:rgba(56,189,248,.10);}
.wcg-lbtn.on{background:linear-gradient(135deg,rgba(37,99,235,.36),rgba(14,165,233,.28));border-color:#38bdf8;color:#e0f2fe;box-shadow:0 0 9px rgba(56,189,248,.24);}
.wcg-meta-pill{font-size:10.5px;font-family:ui-monospace,monospace;color:#7dd3fc;padding:2.5px 8px;border-radius:999px;border:1px solid rgba(56,189,248,.32);background:rgba(16,36,56,.52);white-space:nowrap;}
.wcg-zoom-bar{display:flex;flex-wrap:wrap;align-items:center;gap:4px;}
.wcg-zbtn{padding:4px 8px;font-size:11px;font-family:ui-monospace,monospace;font-weight:800;border-radius:6px;border:1px solid #334155;background:#0f172a;color:#e2e8f0;cursor:pointer;}
.wcg-zbtn:hover{border-color:#38bdf8;color:#7dd3fc;}
.wcg-zbtn.on{background:#0c4a6e;border-color:#38bdf8;color:#e0f2fe;}
.wcg-zbtn.fs{background:#14532d;border-color:#22c55e;color:#dcfce7;}
.wcg-node{cursor:pointer;}
.wcg-node:hover .wcg-box{filter:brightness(1.18);stroke-width:2.5;}
.wcg-node.live-on .wcg-box{stroke:#22c55e !important;stroke-width:3.2 !important;filter:drop-shadow(0 0 12px rgba(34,197,94,.85));}
.wcg-node.sel .wcg-box{stroke:#fde047 !important;stroke-width:3 !important;}
@keyframes wcgDash{to{stroke-dashoffset:-28;}}
.wcg-call-on{stroke:#22d3ee !important;stroke-width:3.5 !important;stroke-dasharray:10 5;animation:wcgDash .65s linear infinite;filter:drop-shadow(0 0 8px rgba(34,211,238,.88));}
.wcg-loop-on{stroke:#f59e0b !important;stroke-width:3.4 !important;stroke-dasharray:8 4;animation:wcgDash .7s linear infinite;filter:drop-shadow(0 0 9px rgba(245,158,11,.88));}
.wcg-ret-flash{stroke:#10b981 !important;stroke-width:3.4 !important;stroke-dasharray:8 4 !important;animation:wcgDash .55s linear infinite;filter:drop-shadow(0 0 10px rgba(16,185,129,.95));}
.cg-trans-strip{display:flex;flex-wrap:wrap;gap:6px;padding:6px 9px;background:#070c17;border:1px solid #1e293b;border-radius:7px;min-height:32px;align-items:center;}
.cg-tr-pill{padding:2.5px 8px;border-radius:5px;font-family:ui-monospace,monospace;font-size:11px;font-weight:700;border:1px solid #243554;background:#0d1526;}

/* Unified Mobile Single-Screen Layout (<= 820px): Zero Overlay Clutter, Fits 390x844 */
.mob-topbar{display:none;align-items:center;gap:6px;height:34px;padding:0 8px;background:#0c1424;border:1px solid #1e2d48;border-radius:8px;margin-bottom:5px;position:relative;z-index:60;}
.mob-dot{width:8px;height:8px;border-radius:999px;background:#64748b;flex-shrink:0;transition:background .15s,box-shadow .15s;}
.mob-dot.live{background:#22c55e;box-shadow:0 0 8px rgba(34,197,94,.75);}
.mob-dot.wait{background:#f59e0b;box-shadow:0 0 8px rgba(245,158,11,.65);}
.mob-fps{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;font-weight:800;color:#e2e8f0;font-variant-numeric:tabular-nums;white-space:nowrap;}
.mob-eng{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:10px;font-weight:900;color:#c4b5fd;background:rgba(91,33,182,.35);border:1px solid rgba(167,139,250,.55);border-radius:999px;padding:1.5px 6px;white-space:nowrap;}
.mob-perc-pill{display:inline-flex;align-items:center;gap:3px;padding:2px 9px;height:24px;border-radius:999px;background:linear-gradient(135deg,#0c4a6e,#0e7490);border:1px solid #22d3ee;color:#e0f2fe;font-size:11px;font-weight:800;white-space:nowrap;cursor:pointer;}
.mob-perc-pill.hidden{display:none !important;}
.mob-more-btn{width:28px;height:24px;padding:0;display:inline-flex;align-items:center;justify-content:center;border-radius:6px;background:#132038;border:1px solid #2b4064;color:#cbd5e1;font-size:14px;font-weight:900;line-height:1;flex-shrink:0;}
.mob-menu-drawer{display:none;position:absolute;top:38px;right:0;min-width:210px;background:rgba(10,17,31,.98);border:1px solid #294166;border-radius:10px;padding:8px;box-shadow:0 12px 30px rgba(0,0,0,.65);z-index:80;flex-direction:column;gap:6px;}
.mob-menu-drawer.open{display:flex;}
.mob-menu-row{display:grid;grid-template-columns:1fr 1fr;gap:5px;}
.mob-menu-drawer button,.mob-menu-drawer a{display:flex;align-items:center;justify-content:center;gap:4px;padding:6px 8px;border-radius:7px;font-size:11.5px;font-weight:800;text-decoration:none;background:#132038;border:1px solid #2a4063;color:#e2e8f0;white-space:nowrap;}
.mob-menu-drawer button.ok{background:#14532d;border-color:#22c55e;color:#dcfce7;}
.mob-menu-drawer button.err{background:#7f1d1d;border-color:#ef4444;color:#fee2e2;}
.mob-menu-drawer button.on{background:#0c4a6e;border-color:#22d3ee;color:#e0f2fe;}
.mob-bev-bar{display:none;align-items:center;justify-content:space-between;gap:6px;height:24px;padding:0 7px;background:#0a1222;border-bottom:1px solid #1a2842;flex-shrink:0;}
.mob-bev-lbl{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:10.5px;font-weight:900;color:#67e8f9;letter-spacing:.2px;white-space:nowrap;}
.mob-bev-chips{display:flex;align-items:center;gap:4px;}
.mob-chip{height:18px;padding:0 7px;border-radius:5px;background:#111d33;border:1px solid #263a5c;color:#94a3b8;font-size:10px;font-weight:800;line-height:1;display:inline-flex;align-items:center;justify-content:center;}
.mob-chip.on{background:#0c4a6e;border-color:#22d3ee;color:#e0f2fe;}
.mob-title,.mob-exp-ic{display:none;}

@media(max-width:820px){
  html,body{overflow-x:hidden;max-width:100vw;}
  .wrap{max-width:100%;padding:5px 7px calc(8px + env(safe-area-inset-bottom));overflow-x:hidden;}
  .bar,.tabs,#xpuAlwaysStrip,#ps5LeaseBoard{display:none !important;}
  .mob-topbar{display:flex !important;}
  .hero-grid{display:flex !important;flex-direction:column;gap:5px;margin-bottom:5px !important;}
  .hero-grid.bev-hidden .hero-bev-col{display:flex !important;}
  .media-col,.hero-bev-col{gap:0;width:100%;min-width:0;}
  .vbox{width:100%;aspect-ratio:16/9;min-height:0 !important;max-height:225px;border-radius:8px;border:1px solid #1e2d48;background:#020617;}
  #vBadge,#cFsdHud{display:none !important;}
  .hero-bev-bar{display:none !important;}
  .mob-bev-bar{display:flex !important;}
  .hero-bev-box{width:100%;aspect-ratio:auto !important;min-height:0 !important;max-height:none !important;height:calc(24px + clamp(235px,38vh,360px));height:calc(24px + clamp(235px,38dvh,360px));border-radius:8px;border:1px solid rgba(34,211,238,.42);}
  .panel{display:none !important;}
  #p-models{display:block !important;padding:0 !important;background:transparent !important;border:none !important;}
  body.mob-pad-open #p-pad{display:block !important;margin-top:6px;padding:6px;}
  #p-models > div{gap:0 !important;}
  #v1Panel,#v22Panel > .m-head,#aiWhyBanner,#liveVitalityCard,#sfCockpitCard,.perc-bar,.s1s0-grid{display:none !important;}
  #v22Panel{display:flex !important;gap:0 !important;}
  #v22Panel > div{gap:0 !important;}
  #mPercRow1{display:grid !important;grid-template-columns:repeat(2,minmax(0,1fr)) !important;gap:6px !important;width:100%;}
  #mPercRow1 > .m-card:nth-child(3){display:none !important;}
  #mPercRow1 .m-card{padding:0 !important;gap:0 !important;border-radius:8px;overflow:hidden;background:#060c18;border:1px solid #1e2d48;cursor:pointer;}
  #mPercRow1 .m-card.mob-expanded{grid-column:1 / -1;border-color:#22d3ee;}
  #mPercRow1 .m-ctitle{height:22px;padding:0 7px;background:#0a1222;border-bottom:1px solid #1a2842;font-size:10.5px;font-weight:800;color:#cbd5e1;flex-shrink:0;}
  #mPercRow1 .m-ctitle .desk-title,#mPercRow1 .m-ctitle .mono{display:none !important;}
  #mPercRow1 .m-ctitle .mob-title{display:inline-flex !important;align-items:center;gap:4px;}
  #mPercRow1 .m-ctitle .mob-exp-ic{display:inline-block !important;font-size:10px;color:#64748b;}
  #mPercRow1 .m-card.mob-expanded .mob-exp-ic{color:#22d3ee;}
  #mPercRow1 .m-imgbox{width:100%;aspect-ratio:16/9 !important;border:none !important;border-radius:0 !important;background:#040812;}
  #mPercRow1 .m-imgbox canvas{width:100%;height:100%;object-fit:contain;}
  #mPercRow1 .m-ph,#mPercRow1 .m-bars,#mPercRow1 .sem-leg{display:none !important;}
}
</style>
</head>
<body>
<div class="wrap">
  <!-- ULTRA-THIN 1-LINE MOBILE TOP BAR (<= 36px, Mobile <= 820px Only) -->
  <div class="mob-topbar" id="mobTopBar">
    <span class="mob-dot" id="mobConnDot" title="PS5 連線狀態"></span>
    <span class="mob-fps" id="mobFps">0 FPS</span>
    <span class="mob-eng" id="mobEnginePill">V2+V4</span>
    <div class="spacer"></div>
    <button type="button" class="mob-perc-pill" id="mobPercBtn" onclick="togglePerception()">開啟感知</button>
    <button type="button" class="mob-more-btn" id="mobMenuBtn" onclick="toggleMobMenu(event)" aria-label="更多控制">⋯</button>
    <div class="mob-menu-drawer" id="mobMenuDrawer">
      <div class="mob-menu-row">
        <button type="button" id="mobMenuConnBtn" class="ok" onclick="act(lite.connected?'disconnect':'connect');closeMobMenu();">⚡ 連線</button>
        <button type="button" id="mobMenuPercBtn" class="on" onclick="togglePerception();closeMobMenu();">👁️ 感知</button>
      </div>
      <div class="mob-menu-row">
        <button type="button" id="mobMenuAiBtn" class="ok" onclick="act(lite.aiRunning?'stop_ai':'start_ai');closeMobMenu();">▶ AI</button>
        <button type="button" id="mobMenuPadBtn" onclick="toggleMobPad();closeMobMenu();">🎮 手把</button>
      </div>
      <div class="mob-menu-row">
        <a href="/bev3d">🧊 BEV 3D</a>
        <a href="/hfsm">🧭 HFSM</a>
      </div>
      <div class="mob-menu-row">
        <a href="/scoreboard">🏆 計分板</a>
        <a href="/sharp3d">✨ SHARP</a>
      </div>
    </div>
  </div>

  <div class="bar">
    <span class="pill desk-only" id="pConn">⚪ 連線中</span>
    <span class="pill mono" id="pAppBuild" style="background:#082f49;border:1px solid #0284c7;color:#7dd3fc;font-weight:800;font-size:10.5px;" title="目前執行中的 PS5 AI Studio Release 版本與編譯時間">v4.0-gpu</span>
    <span class="pill mono desk-only" id="pFps">0 FPS</span>
    <span class="pill desk-only" id="pBranch">待命</span>
    <a href="/hfsm" class="pill mono" id="pHfsm" style="display:none;text-decoration:none;background:#052e2b;border:1px solid #14b8a6;color:#5eead4;font-weight:800;font-size:11px;cursor:pointer;" title="即時 35 節點 Deep HFSM（含 5c-0..5c-6 脫困分支 · 點此開啟互動流程圖）">🧭 HFSM</a>
    <a href="/hfsm" class="pill mono" id="pLoopAlert" style="display:none;text-decoration:none;background:#7f1d1d;border:1px solid #ef4444;color:#fecaca;font-weight:900;font-size:11px;cursor:pointer;box-shadow:0 0 10px rgba(239,68,68,.55);" title="偵測到 HFSM 反覆震盪迴圈（點此開啟熱點除錯面板）">🔴 LOOP</a>
    <span class="pill mono desk-only" id="pHud">HP - • ★0</span>
    <div class="spacer desk-only"></div>
    <button class="desk-only" id="bFsd" onclick="toggleFsdHud()">👁️ 模型預覽</button>
    <button class="desk-only" id="bAr" onclick="toggleVideoAr()" style="display:none;">🎨 畫面疊層</button>
    <button class="on desk-only" id="bMode" onclick="toggleMode()">⚡ H.264 60fps</button>
    <button class="desk-only" id="bVis" onclick="toggleVideo()">👁 隱藏畫面</button>
    <button class="on desk-only" id="bHeroBev" onclick="toggleHeroBev3d()">🧊 3D BEV: ON</button>
    <button id="bConn" class="ok" onclick="act(lite.connected?'disconnect':'connect')">⚡ 連線</button>
    <button id="bPerc" onclick="togglePerception()" title="獨立開關 ANE / CoreML / BEV 感知推論（開啟不啟動 AI；關閉連同 AI 一併停止）">👁️ 開啟感知</button>
    <button id="bAi" onclick="act(lite.aiRunning?'stop_ai':'start_ai')">▶ 開始 AI</button>
    <a href="/bev3d" style="text-decoration:none;background:linear-gradient(135deg,#0c4a6e,#164e63);border:1px solid #22d3ee;color:#cffafe;border-radius:8px;padding:5px 10px;font-size:12px;font-weight:800;white-space:nowrap;">🧊 BEV 3D ↗</a>
    <a href="/hfsm" style="text-decoration:none;background:linear-gradient(135deg,#064e3b,#0e7490);border:1px solid #2dd4bf;color:#ccfbf1;border-radius:8px;padding:5px 10px;font-size:12px;font-weight:800;white-space:nowrap;">🧭 狀態機流程圖 ↗</a>
    <a href="/sharp3d" style="text-decoration:none;background:linear-gradient(135deg,#064e3b,#0f172a);border:1px solid #34d399;color:#d1fae5;border-radius:8px;padding:5px 10px;font-size:12px;font-weight:800;white-space:nowrap;">✨ SHARP 3D ↗</a>
    <a href="/scoreboard" style="text-decoration:none;background:linear-gradient(135deg,#0c4a6e,#1e1b4b);border:1px solid #38bdf8;color:#e0f2fe;border-radius:8px;padding:5px 10px;font-size:12px;font-weight:800;white-space:nowrap;">🏆 30分計分板 ↗</a>
  </div>

  <nav class="tabs" aria-label="主導覽列">
    <button class="tab on" data-t="models" onclick="setTab('models')"><span class="tico">📊</span><span class="tlbl">模型輸出</span></button>
    <button class="tab" data-t="bev3d" onclick="setTab('bev3d')"><span class="tico">🧊</span><span class="tlbl">BEV 3D</span></button>
    <button class="tab" data-t="tree" onclick="setTab('tree')"><span class="tico">🌳</span><span class="tlbl">決策與意圖</span></button>
    <button class="tab" data-t="xpu" onclick="setTab('xpu')"><span class="tico">⚡</span><span class="tlbl">xPU佔用</span></button>
    <button class="tab" data-t="pad" onclick="setTab('pad')"><span class="tico">🎮</span><span class="tlbl">手把</span></button>
  </nav>

  <!-- ALWAYS-VISIBLE xPU LIVE STRIP (DEFAULT ON AT STARTUP!) -->
  <div class="xpu-live-bar" id="xpuAlwaysStrip">
    <span class="xpu-title-chip" onclick="setTab('xpu')" title="點擊開啟完整 xPU 5s 模組統計">⚡ xPU 即時佔用</span>
    <span class="xpu-stat-pill" onclick="setTab('xpu')" title="CPU 即時佔用">
      <b style="color:#22d3ee;">CPU</b>
      <span class="xpu-mini-bar"><span class="xpu-mini-fill" id="xpuBarCpu" style="width:0%;background:#22d3ee;"></span></span>
      <span id="xpuStripCpu">--%</span>
    </span>
    <span class="xpu-stat-pill" onclick="setTab('xpu')" title="Metal GPU 即時佔用 (Minimal Core 0% GPU)">
      <b style="color:#4ade80;">GPU</b>
      <span class="xpu-mini-bar"><span class="xpu-mini-fill" id="xpuBarGpu" style="width:0%;background:#4ade80;"></span></span>
      <span id="xpuStripGpu" style="color:#86efac;">0%</span>
    </span>
    <span class="xpu-stat-pill" onclick="setTab('xpu')" title="Apple Neural Engine V3.3 推論耗時與佔比">
      <b style="color:#c084fc;">ANE</b>
      <span class="xpu-mini-bar"><span class="xpu-mini-fill" id="xpuBarAne" style="width:0%;background:#a855f7;"></span></span>
      <span id="xpuStripAne">--ms</span>
    </span>
    <span class="xpu-stat-pill" onclick="setTab('xpu')" title="串流與 AI 控制迴圈幀率">
      <b style="color:#38bdf8;">FPS</b>
      <span id="xpuStripFps">0 / AI 0</span>
    </span>
    <span class="xpu-stat-pill" onclick="setTab('xpu')" title="AI 記憶體佔用">
      <b style="color:#fb923c;">RAM</b>
      <span id="xpuStripRam">-- MB</span>
    </span>
    <button id="btnXpuDefault" class="v3-ctrl-btn on" style="margin-left:auto;padding:2px 8px;font-size:10px;" onclick="toggleXpuDefaultOn()">⚡ 監控: ON</button>
  </div>

  <!-- LIVE MULTI-AGENT PS5 SANDBOX LEASE QUEUE BOARD -->
  <div class="lease-live-bar idle" id="ps5LeaseBoard">
    <span style="font-weight:900;color:#7dd3fc;white-space:nowrap;">🎮 PS5 沙盒租約佇列</span>
    <span class="lease-holder-pill idle" id="leaseHolderPill">⚪ 沙盒空閒可租用（讀取中...）</span>
    <span class="lease-queue-pill" id="leaseQueuePill" style="color:#94a3b8;">⏳ 排隊中: 無等待佇列 (0)</span>
    <span class="pill mono" id="leaseUtilPill" style="margin-left:auto;background:#09101f;border:1px solid #1e2d48;color:#67e8f9;font-size:10.5px;font-weight:800;">沙盒利用率 0% · 0 輪</span>
  </div>

  <div class="hero-grid" id="heroGrid" style="margin-bottom:6px;">
    <div class="media-col">
      <div class="vbox" id="vbox">
        <span class="vbadge desk-only" id="vBadge">連線串流中...</span>
        <canvas id="cVideo"></canvas>
        <img id="iVideo" alt="PS5">
        <canvas id="cFsdHud"></canvas>
      </div>
    </div>
    <div class="hero-bev-col" id="heroBevCol">
      <div class="hero-bev-box" id="heroBevBox">
        <div class="hero-bev-bar">
          <span class="mono" style="font-size:11px;font-weight:900;color:#67e8f9;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">🧊 3D Occupancy Voxel (64×112×8 · SharpDepth V2 + FlashOcc V4)</span>
          <div style="display:flex;align-items:center;gap:5px;flex-shrink:0;">
            <a href="/bev3d" style="text-decoration:none;background:#0c4a6e;border:1px solid #22d3ee;color:#cffafe;border-radius:6px;padding:2px 7px;font-size:10.5px;font-weight:800;white-space:nowrap;">⛶ 全螢幕 ↗</a>
            <button type="button" onclick="toggleHeroBev3d()" style="padding:2px 7px;font-size:10.5px;border-radius:6px;">✕ 隱藏</button>
          </div>
        </div>
        <div class="mob-bev-bar" id="mobBevBar">
          <span class="mob-bev-lbl">BEV 3D</span>
          <div class="mob-bev-chips">
            <button type="button" class="mob-chip on" id="mobBevBtn3d" onclick="postMobBevPreset('follow')">立體</button>
            <button type="button" class="mob-chip" id="mobBevBtn2d" onclick="postMobBevPreset('top2d')">俯視</button>
            <button type="button" class="mob-chip" id="mobBevBtnReset" onclick="postMobBevPreset('reset')" aria-label="重置視角">↺</button>
          </div>
        </div>
        <iframe id="heroBev3dFrame" title="Live BEV 3D Voxel Viewer"></iframe>
      </div>
    </div>
  </div>

  <!-- TAB 1 (DEFAULT): UNIFIED ALL-MODEL OUTPUT VISUALIZER (FLUSH DIRECTLY INTO DEPTH!) -->
  <div class="panel active" id="p-models" style="padding:0;background:transparent;border:none;">
    <div style="display:flex;flex-direction:column;gap:8px;">
      <!-- V3 ALL-MODEL VISUALIZATION -->
      <div id="v22Panel" style="display:flex;flex-direction:column;gap:8px;">
        <!-- Row 0: Compact V3 Status + Collapsible Advanced Engineering Controls -->
        <div class="m-head" style="flex-direction:column;align-items:stretch;gap:5px;">
          <div class="v3-bar-row">
            <span class="pill mono" id="mEngineBadge" style="background:#172554;border:1px solid #38bdf8;color:#7dd3fc;font-weight:900;">🧠 V3.3-FlowWarp-PhysRisk</span>
            <span id="mEngineSwitchWrap" style="display:inline-flex;gap:3px;align-items:center;" title="世界模型引擎切換（V4.0 尚未安裝時會自動安全退回 V3.3）">
              <button type="button" class="v3-ctrl-btn" id="btnEngAuto" onclick="setV3WorldModelEngine('auto')" style="padding:2px 6px;font-size:10px;">自動</button>
              <button type="button" class="v3-ctrl-btn on" id="btnEngV3" onclick="setV3WorldModelEngine('v3')" style="padding:2px 6px;font-size:10px;">V3.3</button>
              <button type="button" class="v3-ctrl-btn" id="btnEngV4" onclick="setV3WorldModelEngine('v4')" style="padding:2px 6px;font-size:10px;">V4.0</button>
              <button type="button" class="v3-ctrl-btn" id="btnEngV5" onclick="setV3WorldModelEngine('v5')" style="padding:2px 6px;font-size:10px;display:none;">V5 JEPA</button>
            </span>
            <span class="pill mono" id="mEngineFallbackPill" style="display:none;background:#431407;border:1px solid #f97316;color:#fdba74;font-weight:800;font-size:10px;">↩ 自動退回 V3.3</span>
            <span class="pill mono" id="mRunState" style="color:#94a3b8;">⚪ V3 模型待命中</span>
            <span class="pill mono" id="mLatPill" style="color:#bae6fd;">Vision -ms • WM -ms</span>
            <span class="pill mono" id="mSpeedPill" style="color:#67e8f9;">🏎️ 時速 0.00</span>
            <span class="pill mono" id="mRegressBadge" style="margin-left:auto;background:#0f172a;border:1px solid #22c55e;color:#86efac;font-weight:800;">🔄 倒退: 0</span>
          </div>

          <details class="adv-det" id="v3AdvTools">
            <summary class="mono">🛠️ 進階工程控制（單一思維鏈開關・資料錄影・下輪訓練卡點標記）▾</summary>
            <div class="v3-bar-row" style="margin-top:6px;">
              <span class="mono" style="color:#94a3b8;font-size:10.5px;font-weight:800;">🎛️ 單一思維鏈控制：</span>
              <button class="v3-ctrl-btn on" id="btnCfgVlmAssist" onclick="toggleV3Config('vlmAssistEnabled')">🧠 VLM協助: ON</button>
              <button class="v3-ctrl-btn on" id="btnCfgVlmMapSell" onclick="toggleV3Config('vlmMapAndSellOnly')">🗺️ 僅地圖/賣車VLM: ON</button>
              <button class="v3-ctrl-btn on" id="btnCfgStageLock" onclick="toggleV3Config('intentStageLockEnabled')">🔒 防倒退鎖: ON</button>
              <button class="v3-ctrl-btn on" id="btnCfgEventOcr" onclick="toggleV3Config('eventROIOcrEnabled')" title="按需 EventROI OCR（AI 停止時恆為 0%，可隨時關閉省 GPU）">👁️ EventROI OCR: ON</button>
              <button class="v3-ctrl-btn on" id="btnCfgContGpuRoi" onclick="toggleV3Config('continuousEventROIEnabled')" title="Metal GPU 連續 EventROI 匹配開關（關閉可省 GPU）">⚡ GPU EventROI: ON</button>
              <button class="v3-ctrl-btn" id="btnV3Record" onclick="toggleV3Recording()" style="margin-left:auto;">⏺ 開始資料收集錄影</button>
              <span class="mono" id="txtV3CfgMsg" style="color:#94a3b8;font-size:10px;"></span>
            </div>
            <div class="v3-bar-row" style="margin-top:6px;padding-top:5px;border-top:1px dashed #243554;">
              <span class="mono" style="color:#d8b4fe;font-size:10.5px;font-weight:800;">📌 下輪訓練標記：</span>
              <select class="v3-sel" id="selHardGtS1" title="正確 S1 遊戲狀態">
                <option value="map">真值: map (大地圖)</option>
                <option value="menu">真值: menu (選單/攝影)</option>
                <option value="in_vehicle" selected>真值: in_vehicle (車內)</option>
                <option value="on_foot">真值: on_foot (步行)</option>
                <option value="water">真值: water (水域)</option>
                <option value="wanted">真值: wanted (通緝)</option>
                <option value="indoors">真值: indoors (室內)</option>
              </select>
              <select class="v3-sel" id="selHardBtn" title="建議修正按鍵/動作">
                <option value="circle">修正: ○ circle (退出/返回)</option>
                <option value="cross">修正: ✕ cross (確認/賣車)</option>
                <option value="triangle">修正: △ triangle (上車/勾鎖)</option>
                <option value="square">修正: □ square (連按QTE)</option>
                <option value="r2_drive">修正: R2 加速前進</option>
                <option value="l2_brake">修正: L2 減速急煞</option>
                <option value="dpad_right">修正: ▶ dpad_right (換座/展開)</option>
                <option value="none">修正: none (僅修正狀態)</option>
              </select>
              <input id="inHardNote" placeholder="輸入卡點修正指令（如：探索地圖強制按○退出 / 未點火需啟動QTE / 過彎預減速）" style="padding:4px 8px;font-size:11px;min-width:180px;">
              <button class="v3-ctrl-btn tag-btn" id="btnMarkHardEx" onclick="markV3HardExample()">📌 標記此卡點進下輪訓練資料</button>
            </div>
            <div class="mono" id="txtHardTagStatus" style="font-size:10px;color:#cbd5e1;display:none;margin-top:4px;"></div>
          </details>

          <details class="adv-det" id="gpuRoiWorkbench" ontoggle="onGpuRoiToggle(this.open)" style="margin-top:6px;">
            <summary class="mono">⚡ Metal GPU ROI 特徵庫 &amp; 即時匹配工作台（拖曳框選畫面特徵 → 註冊 GPU 2D 掃描 → 複製 JS 規則）▾</summary>
            <div style="display:grid;grid-template-columns:minmax(280px,480px) minmax(260px,1fr);gap:10px;margin-top:8px;align-items:start;">
              <div>
                <div style="display:flex;align-items:center;gap:6px;margin-bottom:5px;flex-wrap:wrap;">
                  <button type="button" class="v3-ctrl-btn on" onclick="captureGpuRoiFrame()">📸 擷取 PS5 畫面</button>
                  <button type="button" class="v3-ctrl-btn" onclick="resetGpuRoiBox()">↺ 重設框選</button>
                  <span class="pill mono" id="gpuRoiMetalBadge" style="margin-left:auto;font-size:10px;background:#0a192f;border:1px solid #38bdf8;color:#7dd3fc;">Metal GPU 待查詢</span>
                </div>
                <div style="position:relative;border:1px solid #334155;border-radius:8px;overflow:hidden;background:#020617;">
                  <canvas id="gpuRoiCanvas" width="480" height="270" style="width:100%;height:auto;display:block;cursor:crosshair;touch-action:none;"></canvas>
                </div>
                <div class="mono" style="font-size:10px;color:#94a3b8;margin-top:4px;display:flex;justify-content:space-between;gap:6px;flex-wrap:wrap;">
                  <span>💡 在畫面上按住滑鼠左鍵拖曳框選目標圖示/字樣/提示條</span>
                  <span id="gpuRoiCoordText" style="color:#38bdf8;">ROI: [0.35, 0.35, 0.65, 0.65]</span>
                </div>
              </div>
              <div style="display:flex;flex-direction:column;gap:6px;">
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:5px;">
                  <input id="gpuFeatId" class="mono" placeholder="特徵 ID (例: key_clone_prompt)" style="padding:5px 7px;font-size:11px;background:#0a111f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;">
                  <input id="gpuFeatLabel" placeholder="中文說明 (例: 複製鑰匙提示)" style="padding:5px 7px;font-size:11px;background:#0a111f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;">
                </div>
                <div style="display:grid;grid-template-columns:repeat(5,1fr);gap:4px;">
                  <label class="mono" style="font-size:9.5px;color:#94a3b8;">x0<input id="gpuRoiX0" type="number" step="0.01" min="0" max="1" value="0.35" oninput="syncGpuRoiFromInputs()" style="width:100%;padding:3px 4px;font-size:10.5px;background:#0a111f;color:#7dd3fc;border:1px solid #243554;border-radius:4px;"></label>
                  <label class="mono" style="font-size:9.5px;color:#94a3b8;">y0<input id="gpuRoiY0" type="number" step="0.01" min="0" max="1" value="0.35" oninput="syncGpuRoiFromInputs()" style="width:100%;padding:3px 4px;font-size:10.5px;background:#0a111f;color:#7dd3fc;border:1px solid #243554;border-radius:4px;"></label>
                  <label class="mono" style="font-size:9.5px;color:#94a3b8;">x1<input id="gpuRoiX1" type="number" step="0.01" min="0" max="1" value="0.65" oninput="syncGpuRoiFromInputs()" style="width:100%;padding:3px 4px;font-size:10.5px;background:#0a111f;color:#7dd3fc;border:1px solid #243554;border-radius:4px;"></label>
                  <label class="mono" style="font-size:9.5px;color:#94a3b8;">y1<input id="gpuRoiY1" type="number" step="0.01" min="0" max="1" value="0.65" oninput="syncGpuRoiFromInputs()" style="width:100%;padding:3px 4px;font-size:10.5px;background:#0a111f;color:#7dd3fc;border:1px solid #243554;border-radius:4px;"></label>
                  <label class="mono" style="font-size:9.5px;color:#fbbf24;">門檻<input id="gpuFeatThr" type="number" step="0.02" min="0.05" max="0.99" value="0.62" style="width:100%;padding:3px 4px;font-size:10.5px;background:#0a111f;color:#fde047;border:1px solid #451a03;border-radius:4px;"></label>
                </div>
                <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                  <button type="button" class="v3-ctrl-btn on" id="btnRegisterGpuFeat" onclick="registerGpuFeature()" style="border-color:#22c55e;color:#86efac;">⚡ 擷取並註冊到 Metal GPU</button>
                  <button type="button" class="v3-ctrl-btn" onclick="refreshGpuFeatures()">🔄 立即重測分數</button>
                  <span class="mono" id="gpuFeatStatusMsg" style="font-size:10px;color:#94a3b8;"></span>
                </div>
                <div class="mono" style="font-size:10px;color:#64748b;background:#060c18;border:1px solid #1e293b;border-radius:6px;padding:4px 7px;">
                  JS 腳本直接呼叫：<code style="color:#a5f3fc;">ctx.gpu.matched("id", 0.62)</code> · <code style="color:#a5f3fc;">ctx.gpu.score("id")</code> · <code style="color:#a5f3fc;">obs.gpuFeatures["id"]</code>
                </div>
                <div id="gpuFeatList" style="display:flex;flex-direction:column;gap:5px;max-height:210px;overflow-y:auto;">
                  <div class="mono" style="font-size:10.5px;color:#64748b;padding:6px;">尚未註冊任何 GPU ROI 特徵（零 GPU/CPU 負擔）</div>
                </div>
              </div>
            </div>
          </details>
        </div>

        <!-- Row 0.2: Crystal-Clear Traditional Chinese Causal Decision Banner ("Why This Action Now?") -->
        <div class="why-banner" id="aiWhyBanner">
          <div class="why-hd">
            <span>🧠 AI 決策因果白話解讀（Why This Action Now?）</span>
            <span class="pill mono" id="aiWhyCatPill" style="padding:1px 8px;font-size:10px;background:#0c4a6e;border:1px solid #38bdf8;color:#e0f2fe;">⚪ 待命觀測</span>
            <span class="sync-pill" id="aiWhySyncPill" style="margin-left:auto;">🧭 小地圖↔3D: ⚪ 無導航</span>
          </div>
          <div class="why-main" id="aiWhyHeadline">⚪ AI 待命中：等待 V3.3 世界模型與 Minimal FSM 即時感知資料...</div>
          <div class="why-sub" id="aiWhySubline">呼叫鏈: main_loop · 點擊「▶ 開始 AI」自動啟動任務閉迴路</div>
        </div>

        <!-- Row 0.35: 1-Minute 1 Hz CPU-Style Live Expected-Score Sparkline Card -->
        <div class="vitality-card" id="liveVitalityCard">
          <div class="vitality-hd">
            <div class="vitality-title-col">
              <div class="vitality-title-row">
                <span id="vitTitle" style="font-size:12px;font-weight:900;color:#22c55e;">📈 即時戰力預期曲線（60s · 1Hz）</span>
                <span class="pill mono" style="padding:1px 6px;font-size:9.5px;background:#0b1220;border:1px solid #243554;color:#94a3b8;">V(t) ∈ [0,100]</span>
              </div>
              <span class="vitality-reason" id="vitReasonPill">⚪ 觀測待命中</span>
            </div>
            <div class="vitality-metrics">
              <div class="vitality-slope-col">
                <span id="vitSlopePill" style="font-size:11px;font-weight:900;color:#94a3b8;">▶ +0.0 /10s</span>
                <span id="vitRawText" style="font-size:9.5px;color:#64748b;">raw 50</span>
              </div>
              <div class="vitality-score-badge" id="vitScoreBadge">
                <span class="vitality-score-num" id="vitScoreNum">50</span>
                <span style="font-size:10px;color:#94a3b8;font-weight:700;">/100</span>
              </div>
            </div>
          </div>

          <div class="vitality-plot-frame">
            <div class="vitality-yaxis">
              <span style="top:0%;">100</span>
              <span style="top:30%;color:#4ade80;">70</span>
              <span style="top:60%;color:#f87171;">40</span>
              <span style="top:100%;">0</span>
            </div>
            <div class="vitality-svg-box">
              <svg class="vitality-svg" id="vitalitySvg" viewBox="0 0 480 90" preserveAspectRatio="none" aria-label="60s Live Vitality Score Sparkline">
                <defs>
                  <linearGradient id="vitAreaGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop id="vitGradTop" offset="0%" stop-color="#22c55e" stop-opacity="0.38" />
                    <stop id="vitGradMid" offset="65%" stop-color="#22c55e" stop-opacity="0.12" />
                    <stop id="vitGradBot" offset="100%" stop-color="#22c55e" stop-opacity="0.02" />
                  </linearGradient>
                </defs>
                <!-- Healthy (>70) & Danger (<40) subtle bands -->
                <rect x="0" y="0" width="480" height="27" fill="rgba(34,197,94,0.05)" />
                <rect x="0" y="54" width="480" height="36" fill="rgba(239,68,68,0.06)" />
                <!-- Vertical 15s time grid lines -->
                <line x1="0" y1="0" x2="0" y2="90" stroke="rgba(255,255,255,0.07)" stroke-width="1" vector-effect="non-scaling-stroke" />
                <line x1="120" y1="0" x2="120" y2="90" stroke="rgba(255,255,255,0.06)" stroke-width="1" vector-effect="non-scaling-stroke" />
                <line x1="240" y1="0" x2="240" y2="90" stroke="rgba(255,255,255,0.06)" stroke-width="1" vector-effect="non-scaling-stroke" />
                <line x1="360" y1="0" x2="360" y2="90" stroke="rgba(255,255,255,0.06)" stroke-width="1" vector-effect="non-scaling-stroke" />
                <line x1="480" y1="0" x2="480" y2="90" stroke="rgba(255,255,255,0.14)" stroke-width="1" vector-effect="non-scaling-stroke" />
                <!-- Horizontal bounds & dashed threshold lines (70 green, 40 red) -->
                <line x1="0" y1="0.5" x2="480" y2="0.5" stroke="rgba(255,255,255,0.08)" stroke-width="1" vector-effect="non-scaling-stroke" />
                <line x1="0" y1="89.5" x2="480" y2="89.5" stroke="rgba(255,255,255,0.08)" stroke-width="1" vector-effect="non-scaling-stroke" />
                <line x1="0" y1="27" x2="480" y2="27" stroke="rgba(34,197,94,0.62)" stroke-width="1.2" stroke-dasharray="5 4" vector-effect="non-scaling-stroke" />
                <line x1="0" y1="54" x2="480" y2="54" stroke="rgba(239,68,68,0.68)" stroke-width="1.2" stroke-dasharray="5 4" vector-effect="non-scaling-stroke" />
                <!-- Area gradient + glow + crisp main stroke -->
                <path id="vitAreaFill" d="" fill="url(#vitAreaGrad)" />
                <path id="vitLineGlow" d="" fill="none" stroke="rgba(34,197,94,0.28)" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke" />
                <path id="vitLineMain" d="" fill="none" stroke="#22c55e" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke" />
              </svg>
              <div class="vitality-now-dot" id="vitNowDot"></div>
            </div>
          </div>
          <div class="vitality-xaxis">
            <span>-60s</span><span>-45s</span><span>-30s</span><span>-15s</span><span style="color:#22d3ee;font-weight:900;">NOW</span>
          </div>

          <div class="vitality-foot">
            <span id="vitSubScores" style="color:#94a3b8;">進度 0/60 · 安全 0/25 · 階段 0/15</span>
            <span class="vitality-surv-pill" id="vitSurvivalPill">🛡️ 建議觸發活命 SF</span>
          </div>
          <div class="vitality-alert" id="vitDropAlert">
            <span>🚨 連續低分警報</span>
            <span id="vitDropAlertText">V(t) &lt; 30 已持續 15s · 請立即檢查卡死/落水或觸發活命 SF</span>
          </div>
        </div>

        <!-- Row 0.5: Live SF Decision Intent Chain & 9-Bin 3-in-1 Corridor Cockpit Card (High Info Density on Default View!) -->
        <div class="sf-intent-card" id="sfCockpitCard">
          <div class="sf-row">
            <span style="font-size:12px;font-weight:900;color:#7dd3fc;">🌳 SF 決策意圖鏈 &amp; 9 格三合一走廊</span>
            <span class="pill mono" id="sfTakeoverBadge" style="padding:1px 7px;font-size:10px;background:#1e1636;border:1px solid #a78bfa;color:#ddd6fe;">接管模式讀取中...</span>
            <div style="display:flex;flex-wrap:wrap;gap:4px;margin-left:auto;">
              <button type="button" class="sf-preset-btn" id="btnSfPreset100" onclick="applyWebTakeoverPreset('sf100')" title="設為 takeoverActConf=1.01 (100% 由三合一走廊 SF 控制駕駛)">🚀 100% SF 接管</button>
              <button type="button" class="sf-preset-btn" id="btnSfPreset80" onclick="applyWebTakeoverPreset('lowconf')" title="設為 takeoverActConf=0.80 / OOD=0.78">⚖️ 低信心 80%</button>
              <button type="button" class="sf-preset-btn" id="btnSfPreset0" onclick="applyWebTakeoverPreset('purenn')" title="設為 takeoverActConf=0.00 (純 V3.3 神經輸出)">🧠 純神經 0%</button>
              <button type="button" class="sf-preset-btn" onclick="setTab('tree')" style="border-color:#38bdf8;color:#7dd3fc;">🌳 Call Graph 圖</button>
              <a href="/api/v3/fsm/graph.html?autolive=1" target="_blank" class="sf-preset-btn" style="text-decoration:none;border-color:#34d399;color:#86efac;">🎛️ 節點編輯器 ↗</a>
              <a href="/scoreboard" class="sf-preset-btn" style="text-decoration:none;border-color:#facc15;color:#fde047;background:#1e1b08;">🏆 30分 Epoch 計分板 ↗</a>
            </div>
          </div>

          <div class="sf-corridor-grid">
            <div style="display:flex;flex-direction:column;gap:5px;justify-content:space-between;">
              <div class="sf-row" id="sfStackRow" style="background:#070c17;border:1px solid #1e293b;border-radius:7px;padding:5px 7px;min-height:30px;">
                <span class="mono" style="color:#64748b;font-size:10.5px;">等待 Minimal FSM 呼叫堆疊...</span>
              </div>
              <div class="sf-row" id="sfK6Row" style="background:#070c17;border:1px solid #1e293b;border-radius:7px;padding:5px 7px;min-height:28px;">
                <span class="mono" style="color:#22d3ee;font-size:10.5px;">🛡️ GF K6 按鍵白名單待命中</span>
              </div>
              <div class="cvmatch-row" id="sfCvMatchRow">
                <span class="mono" id="sfCvMatchText" style="color:#94a3b8;font-size:10.5px;">👁️ 視覺特徵匹配 (cv.match): 待命（0% OCR 純 CPU 特徵引擎就緒）</span>
                <span class="cvmatch-badge" id="sfCvMatchBadge" style="margin-left:auto;">⚪ 待命</span>
              </div>
              <div class="sf-row mono" id="sfTransMini" style="font-size:10px;color:#94a3b8;padding:0 2px;">
                <span>🔄 最近呼叫/回傳：尚無轉換事件</span>
              </div>
            </div>

            <div class="corr9-wrap">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:4px;flex-wrap:wrap;font-family:ui-monospace,monospace;font-size:10px;">
                <strong style="color:#67e8f9;">🛣️ 9-Bin 三合一走廊 (綠=深度 · 藍=道路 · 青/紫=GPS)</strong>
                <span id="sfCorrMeta" style="color:#94a3b8;">路面 -% • 路心 +0.00</span>
              </div>
              <div style="display:flex;align-items:center;justify-content:space-between;gap:4px;font-family:ui-monospace,monospace;font-size:9.5px;">
                <span style="color:#94a3b8;">🧭 小地圖 ↔ 3D 路心同步度：</span>
                <span class="sync-pill" id="sfCorrSyncPill">⚪ 無導航</span>
              </div>
              <div class="corr9-gps">
                <div class="corr9-gps-mid"></div>
                <div class="corr9-gps-pin" id="sfCorrGpsPin" style="left:50%;color:#64748b;">· 無 GPS</div>
              </div>
              <div class="corr9-bins" id="sfCorrBins">
                <div class="corr9-thr" id="sfCorrThr" style="bottom:35%;"></div>
              </div>
            </div>
          </div>
        </div>

        <!-- Row 1: Collapsible Depth / SemSeg / Traj5 Strip + "疊加到圖層" Overlay Control -->
        <div style="display:flex;flex-direction:column;gap:6px;">
          <div class="perc-bar">
            <span style="font-size:11.5px;font-weight:800;color:var(--cyan);">🌊 視覺感知圖層 (Depth / SemSeg / 軌跡方位)</span>
            <span class="mono" id="mPercQuick" style="font-size:10px;color:#94a3b8;">L/C/R - • 路心 -</span>
            <div style="display:flex;align-items:center;gap:5px;margin-left:auto;flex-wrap:wrap;">
              <span id="ovLayerChips" style="display:none;align-items:center;gap:4px;">
                <button class="ov-chip on" id="chipOvDepth" onclick="toggleV3OverlayLayer('depth')">🌊 Depth</button>
                <button class="ov-chip on" id="chipOvSem" onclick="toggleV3OverlayLayer('sem')">🎨 SemSeg</button>
                <button class="ov-chip on" id="chipOvNav" onclick="toggleV3OverlayLayer('nav')">🧭 方位/軌跡</button>
              </span>
              <button class="v3-ctrl-btn" id="btnOverlayV3" onclick="toggleV3Overlay()" style="border-color:#38bdf8;color:#7dd3fc;">🎨 疊加到圖層</button>
              <button class="v3-ctrl-btn" id="btnToggleRow1" onclick="togglePercRow1()" style="padding:4px 8px;">▲ 收合</button>
            </div>
          </div>

          <div class="m-grid3" id="mPercRow1">
            <!-- Card 1: Depth Map + L/C/R Openness Gauges (Zero-Leak Canvas) -->
            <div class="m-card" id="mobTileDepth" onclick="toggleMobTileExpand(this)">
              <div class="m-ctitle"><span class="desk-title">🌊 深度預測 (V3 Depth)</span><span class="mob-title">深度</span><span class="mob-exp-ic">⤢</span><span class="mono" id="mDepSummary" style="color:#94a3b8;font-size:10px;">L/C/R -</span></div>
              <div class="m-imgbox">
                <canvas id="cV22Depth" style="display:none;"></canvas>
                <div class="m-ph" id="phV22Depth">等待 V3 即時深度圖...</div>
              </div>
              <div class="m-bars">
                <div class="m-brow"><span style="color:#cbd5e1;">左側 L</span><div class="m-btrack"><div class="m-bfill" id="barDepL" style="width:85%;background:#22c55e;"></div></div><span id="txtDepL" style="text-align:right;color:#86efac;">85%</span></div>
                <div class="m-brow"><span style="color:#cbd5e1;">正前 C</span><div class="m-btrack"><div class="m-bfill" id="barDepC" style="width:85%;background:#22c55e;"></div></div><span id="txtDepC" style="text-align:right;color:#86efac;">85%</span></div>
                <div class="m-brow"><span style="color:#cbd5e1;">右側 R</span><div class="m-btrack"><div class="m-bfill" id="barDepR" style="width:85%;background:#22c55e;"></div></div><span id="txtDepR" style="text-align:right;color:#86efac;">85%</span></div>
              </div>
            </div>

            <!-- Card 2: 8-Class SemSeg + Road Center & Water % (Zero-Leak Canvas) -->
            <div class="m-card" id="mobTileSeg" onclick="toggleMobTileExpand(this)">
              <div class="m-ctitle"><span class="desk-title">🎨 V3 8類語意分割 (SemSeg)</span><span class="mob-title">語意</span><span class="mob-exp-ic">⤢</span><span class="mono" id="mSemSummary" style="color:#bae6fd;font-size:10px;">路面 - • 水域 0%</span></div>
              <div class="m-imgbox">
                <canvas id="cV22Sem" style="display:none;"></canvas>
                <div class="m-ph" id="phV22Sem">等待 V3 8 類語意分割...</div>
              </div>
              <div class="sem-leg">
                <span class="sem-chip"><i class="sem-sw" style="background:#69bcf0;"></i>天空</span>
                <span class="sem-chip"><i class="sem-sw" style="background:#9252b8;"></i>道路</span>
                <span class="sem-chip"><i class="sem-sw" style="background:#20a8f5;"></i>車輛</span>
                <span class="sem-chip"><i class="sem-sw" style="background:#86766c;"></i>建築</span>
                <span class="sem-chip"><i class="sem-sw" style="background:#4ab256;"></i>植栽</span>
                <span class="sem-chip"><i class="sem-sw" style="background:#24bae0;"></i>水域</span>
                <span class="sem-chip"><i class="sem-sw" style="background:#ee4252;"></i>行人</span>
              </div>
            </div>

            <!-- Card 3: Traj5 Future Path + Clearance Fan + Detections Canvas -->
            <div class="m-card">
              <div class="m-ctitle"><span>🛣️ 軌跡預測與偵測 (Traj5)</span><span class="mono" id="mDetCnt" style="color:#fde047;font-size:10px;">偵測 0 件</span></div>
              <div class="m-imgbox" style="background:#070c17;">
                <canvas id="cModelTraj"></canvas>
              </div>
              <div class="mono" id="mTrajFoot" style="font-size:10px;color:#94a3b8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">路心 +0.00 • GPS 無 • 移動量 0.00</div>
            </div>
          </div>
        </div>

        <!-- Row 2: Side-by-Side Top-3 S1 Game State (Vertical Col) + S0 Decision Confidence & Safety Monitor -->
        <div class="s1s0-grid">
          <div class="m-card">
            <div class="m-ctitle">
              <span>🎯 遊戲狀態 Top-3</span>
              <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;">
                <span class="pill mono" id="mS1Qte" style="padding:1px 7px;font-size:10px;color:#94a3b8;">QTE: 無</span>
                <span class="pill mono" id="mS1Vlm" style="padding:1px 7px;font-size:10px;color:#22d3ee;display:none;">🧠 VLM</span>
              </div>
            </div>
            <div class="s1-top3-col" id="s1Top3Col"></div>
          </div>

          <div class="m-card">
            <div class="m-ctitle">
              <span>🧠 S0 決策信心與安全監控</span>
              <span class="pill mono" id="mFsmPill" style="padding:1px 7px;font-size:10px;color:#38bdf8;">FSM: IDLE</span>
            </div>
            <div class="m-bars">
              <div class="m-brow"><span style="color:#fca5a5;">風險 Risk</span><div class="m-btrack"><div class="m-bfill" id="barRisk" style="width:0%;background:#ef4444;"></div></div><span id="txtRisk" style="text-align:right;">0%</span></div>
              <div class="m-brow" title="Shadow 診斷（100% SF 模式下 V3.3 僅感知）"><span id="lblActConf" style="color:#86efac;">動作信心</span><div class="m-btrack"><div class="m-bfill" id="barActConf" style="width:100%;background:#22c55e;"></div></div><span id="txtActConf" style="text-align:right;">100%</span></div>
              <div class="m-brow" title="Shadow 診斷（100% SF 模式下 V3.3 僅感知）"><span id="lblOod" style="color:#67e8f9;">分佈 OOD</span><div class="m-btrack"><div class="m-bfill" id="barOod" style="width:100%;background:#22d3ee;"></div></div><span id="txtOod" style="text-align:right;">100%</span></div>
              <div class="m-brow"><span style="color:#fdba74;">卡死 Stuck</span><div class="m-btrack"><div class="m-bfill" id="barStuck" style="width:0%;background:#f97316;"></div></div><span id="txtStuck" style="text-align:right;">0%</span></div>
              <div class="m-brow"><span style="color:#d8b4fe;">誤差 RMSE</span><div class="m-btrack"><div class="m-bfill" id="barRmse" style="width:0%;background:#a855f7;"></div></div><span id="txtRmse" style="text-align:right;">0.00</span></div>
              <div class="m-brow"><span style="color:#38bdf8;">時速 Speed</span><div class="m-btrack"><div class="m-bfill" id="barEgoSpeed" style="width:0%;background:#38bdf8;"></div></div><span id="txtEgoSpeed" style="text-align:right;">0.00</span></div>
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:5px;" id="mSafetyFlags"></div>
            <div class="mono" id="mExplainZh" style="font-size:10.5px;color:#e2e8f0;background:#0a111f;border:1px solid #1e293b;border-radius:6px;padding:5px 7px;">V3 世界模型待命中</div>
          </div>
        </div>
      </div>

      <!-- V1 FALLBACK PANEL (auto-shown ONLY if engine switches back to legacy V1 preset!) -->
      <div id="v1Panel" style="display:none;flex-direction:column;gap:8px;">
        <div class="side-perc" id="sidePerc">
          <div class="sp-hd"><span>🎛️ V1 ANE 視覺感知輸出 (CLIP / ViT / ADE20K / 目標鎖定)</span><span class="mono" id="spLat" style="color:var(--mut);">-</span></div>
          <div class="sp-grid">
            <div class="sp-row">
              <div><span class="sp-tag" style="background:#22d3ee;">CLIP-S0</span><b id="spClipTop" style="color:#e0f2fe;">待命</b></div>
              <div class="mono" id="spClipTiles" style="color:var(--mut);font-size:10px;">5切片: -</div>
            </div>
            <div class="sp-row">
              <div><span class="sp-tag" style="background:#34d399;">FastViT</span><b id="spVitTop" style="color:#dcfce7;">待命</b></div>
              <div class="mono" id="spVitObjs" style="color:#fde047;font-size:10px;">物件細分類: -</div>
            </div>
            <div class="sp-row">
              <div><span class="sp-tag" style="background:#60a5fa;">🌊 語意</span><b id="spSemTop" style="color:#bae6fd;">ADE20K 待命</b></div>
            </div>
            <div class="sp-row">
              <div><span class="sp-tag" style="background:#facc15;">🎯 目標</span><b id="spTarget" style="color:#f472b6;">未鎖定</b></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2: UNIFIED MISSION ROADMAP + LIVE SF/GF CALL GRAPH (LOOP + CALL/RETURN) + NODE EDITOR -->
  <div class="panel" id="p-tree" style="padding:8px;">
    <!-- Unified Mission Roadmap & S2 Intent Progress -->
    <div class="rm-card">
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;">
        <span class="ac-mode" id="acMode">🗺️ V3.3 任務路線圖 &amp; SF/GF 狀態機</span>
        <span class="ac-goal" id="acGoal" style="font-size:11.5px;">🎯 目標：-</span>
        <span class="pill mono" id="v3Stage6Summary" style="margin-left:auto;color:#fde047;font-size:10.5px;">階段 1/6 • 0%</span>
      </div>

      <!-- Self-Perception Location Banner -->
      <div class="rm-self mono" id="rmSelfBanner">
        <span style="color:#38bdf8;font-weight:900;">📍 自我感知：</span>
        <span id="rmSelfState" style="color:#fde047;font-weight:800;">辨識中</span>
        <span id="rmSelfSpeed" style="color:#67e8f9;">速度 0.00</span>
        <span class="sync-pill" id="rmSelfSync">⚪ 無導航</span>
        <span id="rmSelfCvMatch" style="color:#94a3b8;font-size:10.5px;">👁️ cv.match 待命</span>
        <span id="rmSelfOwner" style="color:#94a3b8;">控制權: 待命</span>
        <a href="/api/v3/fsm/graph.html?autolive=1" target="_blank" style="margin-left:auto;color:#86efac;text-decoration:none;font-size:10px;border:1px solid #166534;padding:2px 7px;border-radius:5px;background:#052e16;font-weight:800;">🎛️ 完整節點編輯器 ↗</a>
        <a href="/api/v3/fsm_lamps" target="_blank" style="color:#818cf8;text-decoration:none;font-size:10px;border:1px solid #312e81;padding:2px 6px;border-radius:5px;background:#0f172a;">🔍 JSON</a>
      </div>

      <!-- Tab 2 Causal Explanation Banner -->
      <div class="why-banner" id="rmWhyBanner" style="padding:6px 10px;">
        <div class="why-main" id="rmWhyHeadline" style="font-size:11.8px;">🧠 AI 決策因果解讀載入中...</div>
        <div class="why-sub" id="rmWhySubline">呼叫鏈待命中</div>
      </div>

      <div class="v3-stage6-track"><div class="v3-stage6-fill" id="v3Stage6Fill" style="width:16.7%;"></div></div>
      <div class="rm-grid" id="rmStageGrid"></div>

      <div style="display:flex;flex-wrap:wrap;gap:5px;">
        <input id="inGoal" placeholder="輸入目標（如：steal_and_sell_car 或自然語言目標）" style="padding:4px 8px;font-size:11.5px;">
        <button class="ok" style="padding:4px 10px;font-size:11.5px;" onclick="saveMergedGoal()">💾 套用目標</button>
        <button id="bActOnly" onclick="activeOnly=!activeOnly;lastLampsHash='';fetchTabData()" style="padding:4px 9px;font-size:11px;">✨ 僅看執行中</button>
      </div>
    </div>

    <!-- True SF/GF Live Interactive Call Graph (↺ LOOP + CALL ──► + ◄── RETURN) -->
    <div class="cg-sec" id="webCgSection">
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:7px;">
        <strong style="color:#7dd3fc;font-size:13px;">🕸️ SF / GF 即時控制流 Call Graph</strong>
        <div class="wcg-layout-bar" id="wcgLayoutBar" role="tablist" aria-label="Call Graph 佈局切換">
          <button type="button" class="wcg-lbtn on" data-wlayout="adaptive" onclick="wcgSetLayoutMode('adaptive')" title="依容器寬度自動折行 1–4 欄平衡階層（預設）">📐 自適應階層</button>
          <button type="button" class="wcg-lbtn" data-wlayout="spine" onclick="wcgSetLayoutMode('spine')" title="左側主任務縱向流水線 + 右側水平原子技能分支">🧬 縱向脊柱</button>
          <button type="button" class="wcg-lbtn" data-wlayout="focus" onclick="wcgSetLayoutMode('focus')" title="中央展開 activeCallStack 與直接子技能，待命 SF 收納至技能架">🎯 聚焦執行中</button>
        </div>
        <span class="wcg-meta-pill" id="wcgMetaBadge">自適應 · 載入中</span>
        <span class="mono" style="font-size:10.5px;color:#38bdf8;font-weight:800;">━━► CALL</span>
        <span class="mono" style="font-size:10.5px;color:#34d399;font-weight:800;">┈┈► RETURN</span>
        <span class="mono" style="font-size:10.5px;color:#c084fc;font-weight:800;">↺ LOOP</span>
        <span class="mono" style="font-size:10.5px;color:#fbbf24;font-weight:800;">╍╍► K3</span>
        <span class="mono" style="font-size:10.5px;color:#22d3ee;font-weight:800;">🛡️ K6</span>
        <span class="mono" id="skillLampSummary" style="margin-left:auto;font-size:11px;color:#94a3b8;">載入中...</span>
        <div class="wcg-zoom-bar">
          <button type="button" class="wcg-zbtn" onclick="wcgZoomBy(0.84)" title="縮小">🔍 −</button>
          <button type="button" class="wcg-zbtn on" data-wz="fit" onclick="wcgSetZoom('fit')" title="自動適應容器大小（雙擊空白畫布亦可自動適應）">🎯 Fit</button>
          <button type="button" class="wcg-zbtn" data-wz="100" onclick="wcgSetZoom('100')">100%</button>
          <button type="button" class="wcg-zbtn" data-wz="130" onclick="wcgSetZoom('130')">130%</button>
          <button type="button" class="wcg-zbtn" data-wz="160" onclick="wcgSetZoom('160')">160%</button>
          <button type="button" class="wcg-zbtn" onclick="wcgZoomBy(1.18)" title="放大">🔍 +</button>
          <button type="button" class="wcg-zbtn fs" id="btnWebCgFullscreen" onclick="toggleWebCgFullscreen()">⛶ 全螢幕放大 Call Graph</button>
          <button type="button" class="v3-ctrl-btn" id="btnToggleEmbedEditor" onclick="toggleEmbeddedGraphEditor()" style="border-color:#38bdf8;color:#7dd3fc;">🎛️ 展開內嵌節點編輯器</button>
        </div>
      </div>

      <div class="cg-svg-wrap" id="webCgSvgWrap">
        <svg id="webCallGraphSvg"></svg>
      </div>

      <div id="webCgNodeDetail" class="mono" style="padding:7px 10px;background:#070c17;border:1px solid #1e2d48;border-radius:7px;font-size:11.5px;color:#cbd5e1;">
        💡 點擊任一 SF / GF 節點檢視詳情與開啟節點編輯器 · 拖曳空白畫布平滑平移 <code>(panX, panY)</code> · 滾輪縮放 · 雙擊空白處或按 <code>🎯 Fit</code> 自動適應視窗。
      </div>

      <!-- Recent CALL / RETURN / LOOP Transition Feed -->
      <div class="cg-trans-strip" id="webCgTransitions">
        <span class="mono" style="font-size:11px;color:#64748b;">🔄 即時 CALL / RETURN / LOOP 轉換流：等待 Minimal FSM 事件...</span>
      </div>

      <!-- Optional Embedded Zero-CDN Full Node Editor (/api/v3/fsm/graph.html) -->
      <div id="webCgEditorWrap" style="display:none;border:1px solid #38bdf8;border-radius:9px;overflow:hidden;background:#0b0f17;">
        <iframe id="webCgEditorFrame" title="FSM Call Graph Live Node Editor" style="width:100%;height:780px;border:0;display:block;"></iframe>
      </div>
    </div>

    <!-- Slot 1 Guard FSM K2–K6 Status Strip (Legacy 13 S0 Rules Retired) -->
    <div class="lamp-sec">
      <div class="lamp-hd">
        <span style="color:#fb923c;">🛡️ Slot 1 Guard FSM 硬性安全邊界（K2–K5 30s/8s 守衛 + K6 9 階段按鍵硬遮罩）</span>
        <span class="mono" id="guardLampSummary" style="font-size:10.5px;color:#94a3b8;">5 守衛監控中</span>
      </div>
      <div class="lamp-grid" id="guardLampGrid">載入中...</div>
    </div>

    <!-- Compact 12 SF Status Cards -->
    <details style="margin-bottom:6px;">
      <summary class="mono" style="cursor:pointer;color:#86efac;font-size:11px;padding:3px 2px;">🧩 展開 12 個 Slot 2 Skill FSM 節點清單與呼叫計數</summary>
      <div class="lamp-grid" id="skillLampGrid" style="margin-top:6px;">載入中...</div>
    </details>

    <!-- Collapsible Causal Intent Transition Log -->
    <details style="margin-top:4px;">
      <summary class="mono" style="cursor:pointer;color:#94a3b8;font-size:11px;padding:3px 2px;">🧭 展開意圖切換因果紀錄 (<span id="itCnt">0 筆</span>)</summary>
      <div id="itPath" class="mono" style="font-size:10px;color:#64748b;margin:3px 0;"></div>
      <div style="display:flex;gap:4px;margin:5px 0;">
        <button class="on" id="itFAll" onclick="setItFilter('all')" style="padding:2px 7px;font-size:10.5px;">全部</button>
        <button id="itFMajor" onclick="setItFilter('major')" style="padding:2px 7px;font-size:10.5px;">僅意圖切換</button>
        <button id="itFS005" onclick="setItFilter('s005')" style="padding:2px 7px;font-size:10.5px;">僅搶佔/看門狗</button>
      </div>
      <div id="itList" style="max-height:240px;overflow-y:auto;">尚無紀錄</div>
    </details>
  </div>

  <!-- TAB 3: xPU PAST-5s TIME SHARE + ALWAYS-VISIBLE PER-MODULE TABLE -->
  <div class="panel" id="p-xpu" style="padding:8px;">
    <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-bottom:7px;">
      <strong style="color:var(--cyan);font-size:12px;">⚡ xPU 過去 5s 時間佔比與模組執行統計</strong>
      <span class="pill mono" id="xpuAlertPill" style="color:#4ade80;font-size:10.5px;">幀距 -ms • H264 -ms</span>
      <button id="bXpuPause" style="margin-left:auto;padding:3px 8px;font-size:11px;" onclick="toggleXpuPause()">⏸ 暫停</button>
    </div>

    <div class="mono" id="xpuHover" style="margin-bottom:7px;padding:5px 8px;border-radius:7px;background:#0a111f;border:1px solid #1e2d48;font-size:10.5px;color:#fde047;min-height:26px;display:flex;align-items:center;">點擊或滑過色塊檢視過去 5s 各模組時間佔比</div>

    <!-- Clean Single-Window (Past 5s) CPU / GPU / ANE Stacked Bars -->
    <div class="stk-grid" id="xpuStackedGrid" style="grid-template-columns:1fr;gap:6px;margin-bottom:7px;"></div>

    <!-- Compact Dynamic Memory Bar -->
    <div class="mem-card" id="xpuMemCard" style="margin-bottom:8px;">
      <div class="stk-hd">
        <span style="color:#fb923c;">🧠 MEM 記憶體組成</span>
        <span class="mono" id="xpuMemTotal" style="color:#fde047;">AI 總計 - / 系統 - GB</span>
      </div>
      <div class="mem-bar" id="xpuMemBar"></div>
      <div class="mem-legend mono" id="xpuMemLegend">載入中...</div>
    </div>

    <!-- Always-Visible Per-Module Execution Table (Time / Share / Count / Avg FPS / Avg Latency) -->
    <div style="overflow-x:auto;background:#0a111f;border:1px solid #1e2d48;border-radius:8px;padding:4px 6px;">
      <table class="xpu-tbl mono" style="margin-top:0;">
        <thead>
          <tr>
            <th>泳道</th>
            <th>模組</th>
            <th>5s 執行時間 (佔比)</th>
            <th>次數</th>
            <th>平均 FPS</th>
            <th>平均耗時</th>
          </tr>
        </thead>
        <tbody id="xpuTaskBody"><tr><td colspan="6" style="color:var(--mut)">載入中...</td></tr></tbody>
      </table>
    </div>
  </div>

  <!-- TAB 4: ULTRA-COMPACT MOBILE-READY DUALSENSE CONTROLLER (NO LOCK BUTTON — ALWAYS READY!) -->
  <div class="panel" id="p-pad" style="padding:6px;">
    <div style="display:flex;align-items:center;gap:6px;margin-bottom:5px;flex-wrap:wrap;">
      <button onclick="releaseAllPad()" style="padding:3px 9px;font-size:11px;">⏹ 全部放開</button>
      <span class="mono" id="pTx" style="color:var(--mut);font-size:10.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;">輸出：-</span>
    </div>
    <div class="ds-pad" id="padArea">
      <div class="ds-shoulders">
        <button class="ds-btn trig" data-key="l2">L2<small>煞車/瞄準</small></button>
        <button class="ds-btn" data-key="l1">L1<small>武器輪</small></button>
        <button class="ds-btn touchpad" data-key="touchpad">TOUCH</button>
        <button class="ds-btn" data-key="r1">R1<small>掩體/手煞</small></button>
        <button class="ds-btn trig" data-key="r2">R2<small>油門/射擊</small></button>
      </div>

      <div class="ds-main">
        <div class="ds-dpad">
          <div></div><button class="ds-btn" data-key="dpad_up">▲</button><div></div>
          <button class="ds-btn" data-key="dpad_left">◀</button>
          <div class="ds-dpad-mid">D</div>
          <button class="ds-btn" data-key="dpad_right">▶</button>
          <div></div><button class="ds-btn" data-key="dpad_down">▼</button><div></div>
        </div>

        <div class="ds-center-col">
          <div class="ds-sys-row">
            <button class="ds-btn" data-key="share" style="padding:4px 2px;font-size:9.5px;">SHARE</button>
            <button class="ds-btn" data-key="options" style="padding:4px 2px;font-size:9.5px;">OPT</button>
          </div>
          <button class="ds-btn ps-home" data-key="ps">PS</button>
          <button class="ds-btn" data-key="focus" style="padding:4px 2px;font-size:9.5px;border-color:#a855f7;color:#d8b4fe;">L3+R3</button>
        </div>

        <div class="ds-face">
          <div></div><button class="ds-btn" data-key="triangle" style="color:#4ade80;border-color:rgba(74,222,128,.45);">△</button><div></div>
          <button class="ds-btn" data-key="square" style="color:#f472b6;border-color:rgba(244,114,182,.45);">□</button>
          <div class="ds-dpad-mid" style="border-radius:999px;">●</div>
          <button class="ds-btn" data-key="circle" style="color:#f87171;border-color:rgba(248,113,113,.45);">○</button>
          <div></div><button class="ds-btn" data-key="cross" style="color:#60a5fa;border-color:rgba(96,165,250,.45);">✕</button><div></div>
        </div>
      </div>

      <div class="ds-sticks">
        <div class="ds-stick-wrap">
          <div class="ds-stick-zone" id="stickZoneL">
            <div class="ds-stick-ch"></div><div class="ds-stick-cv"></div>
            <div class="ds-stick-knob" id="stickKnobL">L</div>
          </div>
          <div class="ds-stick-bar">
            <button class="ds-btn" data-key="l3" style="padding:4px 9px;font-size:10px;">L3</button>
            <span class="mono" id="stickReadL" style="font-size:9.5px;color:var(--mut);min-width:56px;text-align:center;">中立</span>
          </div>
        </div>
        <div class="ds-stick-wrap">
          <div class="ds-stick-zone" id="stickZoneR">
            <div class="ds-stick-ch"></div><div class="ds-stick-cv"></div>
            <div class="ds-stick-knob" id="stickKnobR">R</div>
          </div>
          <div class="ds-stick-bar">
            <button class="ds-btn" data-key="r3" style="padding:4px 9px;font-size:10px;">R3</button>
            <span class="mono" id="stickReadR" style="font-size:9.5px;color:var(--mut);min-width:56px;text-align:center;">中立</span>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB: LIVE BEV 3D VOXEL VIEWER -->
  <div id="p-bev3d" class="panel" style="padding:8px;">
    <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;flex-wrap:wrap;">
      <span style="font-weight:800;font-size:13px;color:#cffafe;">🧊 3D Occupancy Voxel (64×112×8 · SharpDepth V2 + FlashOcc V4)</span>
      <a href="/bev3d" style="text-decoration:none;background:linear-gradient(135deg,#0c4a6e,#164e63);border:1px solid #22d3ee;color:#cffafe;border-radius:7px;padding:4px 10px;font-size:11.5px;font-weight:800;">⛶ 全螢幕開啟 /bev3d ↗</a>
    </div>
    <iframe id="bev3dTabFrame" title="Live BEV 3D Voxel Viewer" style="width:100%;height:min(72vh,640px);min-height:460px;border:1px solid #1e3a5f;border-radius:10px;background:#060b14;display:block;"></iframe>
  </div>
</div>

<script>
let lite = {};
let curTab = 'models';
let lastV22Data = null;
let v22PollTimer = null;
let v22ImgTick = 0;
let streamMode = (typeof VideoDecoder === 'function' && typeof EncodedVideoChunk === 'function') ? 'h264' : 'mjpg';
let videoHidden = false;
let padUnlocked = true;
let activeOnly = false;
let treeCompact = true;
let wireMode = 'off';
let selNodeId = null;
let lastTreeData = null;
let lastNodesById = {};
let itFilter = 'all';
let lastChainData = null;
let lastFlashSig = '';
let goalsLoaded = false;
let lastTreeHash = '', lastChainHash = '';
let xpuWindowSec = 5, xpuPaused = false, xpuDefaultOn = true, lastXpuData = null, lastXpuBoxes = [], xpuHoverX = -1;
let webFsmOverrides = null;
let webSelectedCgNodeId = null;
let lastFsmLampsData = null;
let lastLeaseData = null;

const WEB_QTE_ZH = {
  none: '無提示',
  door_prompt: '車門互動 (△)',
  lockpick_hotwire: '開鎖/點火 (R環)',
  menu_confirm: '選單確認 (✕/○)'
};

function webFriendlyTagZh(rawTag) {
  const clean = String(rawTag || '').trim();
  if (!clean || clean === 'NONE' || clean.includes('neural_passthrough')) return '🧠 V3.3 神經直通';
  const low = clean.toLowerCase();
  if (low.includes('corridor_sf_drive') || low.includes('opt_a_drive_pass')) return '🛣️ 三合一走廊巡航';
  if (low.includes('steal_getaway')) return '🚗 點火後穩定起步';
  if (low.includes('ego_stuck_rev')) return '⏪ 受阻倒車脫困';
  if (low.includes('side_keepout')) return '🚧 側向防擦撞修正';
  if (low.includes('pullout_creep')) return '🚗 起步緩行切出';
  if (low.includes('ood_caution')) return '⚠️ 陌生場景降速';
  if (low.includes('k3_engine_off') || low.includes('hotwire') || low.includes('mash_circle')) return '🔑 K3 接線點火';
  if (low.includes('lockpick_hold_peak')) return '🎯 R環紅點鎖定推桿';
  if (low.includes('lockpick')) return '🔓 掃描 R環開鎖';
  if (low.includes('switch_seat')) return '💺 副駕換回駕駛座';
  if (low.includes('set_paynspray_waypoint_wait')) return '🗺️ 地圖動畫穩定等待';
  if (low.includes('set_paynspray_waypoint') || low.includes('menu_atlas')) return '🗺️ 噴漆店選單導航';
  if (low.includes('sell_menu')) return '💰 噴漆店賣車確認';
  if (low.includes('hold_tri') || low.includes('door_prompt')) return '🚗 長按△開門上車';
  if (low.includes('break_window') || low.includes('mash_square')) return '⬜ 連按□破窗/互動';
  if (low.includes('wake_cam')) return '🎥 喚醒視角掃描';
  if (low.includes('lock_dock_at_door')) return '🚪 已精準停靠車門';
  if (low.includes('lock_sidestep')) return '🚧 步行繞開障礙柱';
  if (low.includes('lock_approach_flank')) return '🎯 PD視覺伺服貼近車門';
  if (low.includes('lock_acquire_target')) return '🔍 走廊掃視鎖定目標車';
  if (low.includes('sysid_pack')) return '🧪 V4.0 SysID 物理激發採集';
  if (low.includes('scan_for_car') || low.includes('approach') || low.includes('target')) return '🎯 步行鎖車接近';
  return '🧩 ' + clean.replace(/^pos:/, '');
}

function webComputeCalibratedSpeed(d) {
  const s1St = String(d.s1State || 'unknown');
  const raw = Math.max(0, Number(d.egoSpeed || 0));
  const motion = Number(d.motionEma || 0);
  const flow = Number(d.flowMagMean || 0);
  const actC = d.actCont || {};
  const lastAct = (d.minimalFSM && d.minimalFSM.lastAction) || {};
  const r2 = Math.max(Number(actC.r2 || 0) / 255, Number(lastAct.r2 || 0));
  const l2 = Math.max(Number(actC.l2 || 0) / 255, Number(lastAct.l2 || 0));

  if (['map', 'menu', 'loading', 'cutscene'].includes(s1St)) {
    return { cal01: 0, raw, isIdle: true, color: '#94a3b8', badgeZh: `⏸️ 介面靜止 (raw ${raw.toFixed(2)})`, gaugeZh: `靜止 (${raw.toFixed(2)})` };
  }
  if ((motion < 0.35 && r2 < 0.05 && flow < 0.015) || (raw < 0.23 && motion < 0.22 && r2 < 0.05)) {
    return { cal01: 0, raw, isIdle: true, color: '#fb923c', badgeZh: `🛑 靜止怠速 (raw ${raw.toFixed(2)})`, gaugeZh: `怠速 (${raw.toFixed(2)})` };
  }
  if (s1St === 'on_foot') {
    const cal = Math.max(0.06, Math.min(1, Math.max(raw - 0.08, motion * 0.26)));
    return { cal01: cal, raw, isIdle: false, color: '#34d399', badgeZh: `🚶 步行移動 ${cal.toFixed(2)}`, gaugeZh: `${cal.toFixed(2)}` };
  }
  if (l2 > 0.32 && r2 < 0.08) {
    const cal = Math.max(0.06, Math.min(1, Math.max(0, raw - 0.08)));
    return { cal01: cal, raw, isIdle: false, color: '#facc15', badgeZh: `⏪ 煞車/倒車 (raw ${raw.toFixed(2)})`, gaugeZh: `倒車 ${raw.toFixed(2)}` };
  }
  const cal = Math.max(0.04, Math.min(1, (raw - 0.11) / 0.89));
  const pref = cal < 0.22 ? '🚗 慢行起步' : '🏎️ 行駛中';
  return { cal01: cal, raw, isIdle: false, color: '#38bdf8', badgeZh: `${pref} ${cal.toFixed(2)} (raw ${raw.toFixed(2)})`, gaugeZh: `${cal.toFixed(2)}` };
}

function webComputeGpsAndSync(d) {
  const mn = d.minimapNav || {};
  const mmConf = Number(d.minimapGpsConf || 0);
  const mmSteer = Number(d.minimapNavSteer || 0);
  const routeCol = String(mn.gpsRouteColor || '').toLowerCase();
  const isCyan = routeCol.includes('cyan') || routeCol.includes('blue');
  const hasMm = !!mn.gpsRouteDetected || mmConf >= 0.25 || Math.abs(mmSteer) > 0.015;
  const hasAux = !!(d.gpsDetected || d.hasGpsAux);
  const hasAnyGps = hasMm || hasAux;
  let navSteer = 0;
  if (mn.gpsRouteDetected && Number.isFinite(Number(mn.correctedNavSteer))) navSteer = Number(mn.correctedNavSteer);
  else if (hasMm) navSteer = mmSteer;
  else if (hasAux) navSteer = Number(d.navSteerAux || 0);
  navSteer = Math.max(-1, Math.min(1, navSteer));

  const sgn = navSteer >= 0 ? '+' : '';
  let gpsBadgeZh = '⚪ 無GPS', gpsPinZh = '· 無 GPS 路線', gpsColor = '#64748b';
  if (hasMm && isCyan) {
    gpsBadgeZh = `🔵 青線GPS ${sgn}${navSteer.toFixed(2)}`;
    gpsPinZh = `▼ 青線GPS ${sgn}${navSteer.toFixed(2)}${mmConf > 0 ? ' (' + Math.round(mmConf * 100) + '%)' : ''}`;
    gpsColor = '#22d3ee';
  } else if (hasMm) {
    gpsBadgeZh = `🟣 紫線GPS ${sgn}${navSteer.toFixed(2)}`;
    gpsPinZh = `▼ 紫線GPS ${sgn}${navSteer.toFixed(2)}${mmConf > 0 ? ' (' + Math.round(mmConf * 100) + '%)' : ''}`;
    gpsColor = '#c084fc';
  } else if (hasAux) {
    gpsBadgeZh = `🧭 導航GPS ${sgn}${navSteer.toFixed(2)}`;
    gpsPinZh = `▼ 導航GPS ${sgn}${navSteer.toFixed(2)}`;
    gpsColor = '#38bdf8';
  }

  const hasRoad = !!d.hasRoad;
  const roadFrac = Number(d.roadFrac || 0);
  const rcx = Number(d.roadCenterX || 0);
  const lcr = d.depthClearanceLCR || [0.85, 0.85, 0.85];
  const d9 = Array.isArray(d.corridorDepth9) && d.corridorDepth9.length === 9 ? d.corridorDepth9 : null;
  const r9 = Array.isArray(d.corridorRoad9) && d.corridorRoad9.length === 9 ? d.corridorRoad9 : null;
  let syncPillZh = '⚪ 無導航', syncColor = '#94a3b8', syncBorder = '#334155', syncDelta = 0, syncScore = 0;
  if (hasAnyGps) {
    if (!hasRoad && roadFrac < 0.05) {
      syncDelta = Math.abs(navSteer);
      syncPillZh = '🟠 3D無路 (依小地圖)';
      syncColor = '#fdba74'; syncBorder = '#f97316';
    } else {
      const corrX = [-0.88, -0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66, 0.88];
      const rcxC = Math.max(-1, Math.min(1, rcx));
      const drW = corrX.map((xi, i) => {
        const rv = r9 ? Math.max(0, Math.min(1, Number(r9[i] || 0))) : (0.65 * Math.exp(-((xi - rcxC) ** 2) / (2 * 0.45 * 0.45)));
        const dvRaw = d9 ? Math.max(0, Math.min(1, Number(d9[i] || 0))) : 0.75;
        const dv = dvRaw < 0.30 ? 0 : dvRaw;
        return dv * rv;
      });
      const wTot = drW.reduce((a, b) => a + b, 0);
      const x3d = wTot > 1e-5 ? corrX.reduce((acc, xi, i) => acc + xi * drW[i], 0) / wTot : rcxC;
      syncDelta = Math.abs(navSteer - x3d);
      let nkW = 0, nfSum = 0;
      corrX.forEach((xi, i) => {
        const kw = Math.exp(-((xi - navSteer) ** 2) / (2 * 0.28 * 0.28));
        nkW += kw; nfSum += kw * drW[i];
      });
      const corrFeas = Math.max(0, Math.min(1, (nkW > 1e-6 ? (nfSum / nkW) : 0) / 0.42));
      const headingAgree = Math.max(0, Math.min(1, 1 - syncDelta / 1.10));
      let camAlign = 1.0;
      if (mn.arrowDetected) {
        const rawA = Math.abs(Number(mn.arrowHeadingDeg || 0)) % 360;
        const absArrow = rawA > 180 ? (360 - rawA) : rawA;
        if (absArrow > 30) camAlign = Math.max(0, Math.min(1, Math.cos(Math.min(90, absArrow) * Math.PI / 180)));
      }
      syncScore = Math.max(0, Math.min(1, camAlign * (0.55 * headingAgree + 0.45 * corrFeas)));
      const centerOpen = ((drW[3] + drW[4] + drW[5]) / 3) >= 0.24;
      const scPct = Math.round(syncScore * 100);
      if (syncScore >= 0.68) {
        syncPillZh = `🟢 同步一致 (${scPct}%·Δ${syncDelta.toFixed(2)})`;
        syncColor = '#86efac'; syncBorder = '#22c55e';
      } else if (syncScore >= 0.35 && Math.abs(navSteer) >= 0.28 && centerOpen) {
        syncPillZh = `🟡 路口預轉彎 (${scPct}%·等3D缺口)`;
        syncColor = '#fde047'; syncBorder = '#eab308';
      } else {
        syncPillZh = `🔴 鏡頭/高架失步 (${scPct}%·3D主控)`;
        syncColor = '#fca5a5'; syncBorder = '#ef4444';
      }
    }
  }
  return { hasAnyGps, hasMm, isCyan, navSteer, gpsBadgeZh, gpsPinZh, gpsColor, syncDelta, syncScore, syncPillZh, syncColor, syncBorder };
}

function webBuildCausalMeaning(d) {
  const mf = d.minimalFSM || {};
  const gf = mf.guardFlags || {};
  const lm = mf.lastMatch || {};
  const actC = d.actCont || {};
  const lastAct = mf.lastAction || {};
  const spd = webComputeCalibratedSpeed(d);
  const gps = webComputeGpsAndSync(d);

  const r2 = Math.max(Number(actC.r2 || 0) / 255, Number(lastAct.r2 || 0));
  const l2 = Math.max(Number(actC.l2 || 0) / 255, Number(lastAct.l2 || 0));
  const lx = actC.lx ? (Number(actC.lx) / 32767) : Number(lastAct.lx || 0);
  const ly = actC.ly ? (Number(actC.ly) / 32767) : Number(lastAct.ly || 0);
  const rx = actC.rx ? (Number(actC.rx) / 32767) : Number(lastAct.rx || 0);
  const ry = actC.ry ? (Number(actC.ry) / 32767) : Number(lastAct.ry || 0);
  const btns = Array.from(new Set([...(actC.activeKeys || []), ...(lastAct.buttons || [])]));

  const stack = Array.isArray(mf.activeCallStack) && mf.activeCallStack.length
    ? mf.activeCallStack
    : (mf.active && mf.entrySkill ? [mf.entrySkill] : []);
  const leaf = stack.length ? stack[stack.length - 1] : '';
  const lastTag = String(mf.lastTag || '');
  const lowTag = lastTag.toLowerCase();
  const lowLeaf = leaf.toLowerCase();
  const k6Stage = String(gf.actionMaskStage || '');
  const k6Blocked = Number(gf.actionMaskBlockedCount || 0);
  const masked = Array.isArray(gf.lastMaskedInputs) ? gf.lastMaskedInputs : [];
  const k6Suffix = masked.length ? `（🛡️ K6 已攔截雜訊鍵: ${masked.join(', ')}）` : '';

  const depth9 = Array.isArray(d.corridorDepth9) && d.corridorDepth9.length === 9 ? d.corridorDepth9 : null;
  const lcr = d.depthClearanceLCR || [0.85, 0.85, 0.85];
  const cClrPct = Math.round((depth9 ? Number(depth9[4]) : Number(lcr[1] ?? 0.85)) * 100);
  const rcx = Number(d.roadCenterX || 0);
  const rcxSgn = rcx >= 0 ? '+' : '';
  const roadDesc = !d.hasRoad
    ? '無明顯道路語意'
    : (Math.abs(rcx) <= 0.08 ? `路心居中 (${rcxSgn}${rcx.toFixed(2)})` : `路心${rcx > 0 ? (rcx > 0.24 ? '偏右' : '微右') : (rcx < -0.24 ? '偏左' : '微左')} (${rcxSgn}${rcx.toFixed(2)})`);

  const cmScore = Math.max(0, Math.min(1, Number(lm.score || 0)));
  const cmHas = cmScore > 0.001;
  const cmPct = Math.round(cmScore * 100);
  const s1St = String(d.s1State || 'unknown');
  const s1Zh = String(d.s1StateZh || '❓ 辨識中');
  const fmtPct = v => `${v >= 0 ? '+' : ''}${Math.round(v * 100)}%`;

  const chainStr = stack.length ? stack.join(' ➔ ') : String(mf.entrySkill || 'main_loop');
  let sublineZh = `呼叫鏈: ${chainStr} · 狀態: ${webFriendlyTagZh(lastTag)}${(k6Stage && k6Stage !== 'none') ? ` · 🛡️ K6[${k6Stage}] 累計攔截 ${k6Blocked}` : ''}`;
  let catZh = '🚗 三合一走廊巡航', headlineZh = '', accent = '#22d3ee';

  const dets = Array.isArray(d.detections) ? d.detections : [];
  const extVeh = dets.find(x => x && !x.isEgo && (x.classIndex === 0 || String(x.label || '').toLowerCase() === 'vehicle'));

  if (mf.emergencyStop) {
    catZh = '🛑 護欄急停'; accent = '#ef4444';
    headlineZh = `🛑 Slot 1 安全護欄強制急停（${mf.stopReason || '安全守衛觸發'}）→ 已切斷全部搖桿與油門輸出`;
  } else if (d.humanTakeover) {
    catZh = '🎮 手把接管'; accent = '#fb923c';
    headlineZh = `🎮 P0 實體手把接管中：玩家手動操控最高優先 → AI 暫停輸出（${s1Zh} · ${spd.badgeZh}）`;
  } else if (!d.aiRunning && !mf.active) {
    catZh = '⚪ 待命觀測'; accent = '#38bdf8';
    headlineZh = `⚪ AI 待命中：目前畫面「${s1Zh}」· ${spd.badgeZh} · 前方淨空 ${cClrPct}% · ${gps.gpsBadgeZh}`;
    sublineZh = `點擊「▶ 開始 AI」由 ${mf.entrySkill || 'main_loop'} 自動啟動閉迴路任務`;
  } else if (lowLeaf.includes('lockpick') || lowTag.includes('lockpick') || d.s1QTE === 'lockpick_hotwire') {
    catZh = '🔑 點火/開鎖 QTE'; accent = '#facc15';
    const scTxt = cmHas ? `score=${cmScore.toFixed(2)}` : `信心 ${Math.round(Number(d.qteConfidence || 0) * 100)}%`;
    headlineZh = `🔑 車內點火 QTE：掃描 (R) 圓環紅區甜蜜點 (${scTxt}) → 右搖桿推向峰值 (${rx >= 0 ? '+' : ''}${rx.toFixed(2)}, ${ry >= 0 ? '+' : ''}${ry.toFixed(2)})${k6Suffix}`;
  } else if (gf.k3NeedsHotwire || lowLeaf.includes('hotwire') || lowTag.includes('hotwire') || lowTag.includes('k3_engine_off') || k6Stage === 'qte_mash_circle') {
    catZh = '🔑 K3 接線點火'; accent = '#fb923c';
    headlineZh = `🔑 K3 未點火救援：偵測車內踩油門仍零速（引擎未發動）→ 自動連按 ○ / R 搖桿脈衝接線點火${k6Suffix}`;
  } else if (lowLeaf.includes('switch_seat') || lowTag.includes('switch_seat') || k6Stage === 'switch_seat') {
    catZh = '💺 副駕換座'; accent = '#34d399';
    headlineZh = `💺 副駕自動換座：右下角視覺特徵比對「換座位 ▷」${cmHas ? ' (' + cmPct + '%)' : ''} → 點按 ▶ 方向鍵切回駕駛座${k6Suffix}`;
  } else if (lowLeaf.includes('mash_square') || lowTag.includes('break_window') || lowTag.includes('mash_square') || k6Stage === 'qte_mash_square') {
    catZh = '⬜ 破窗/連按 QTE'; accent = '#f472b6';
    headlineZh = `⬜ 方塊互動 QTE：視覺偵測 □ 提示${cmHas ? ' (' + cmPct + '%)' : ''} → 連按 □ 破窗/解鎖進入車內${k6Suffix}`;
  } else if (lowTag.includes('hold_tri') || lowTag.includes('door_prompt') || k6Stage === 'door_prompt_triangle' || d.s1QTE === 'door_prompt') {
    catZh = '🚗 車門上車'; accent = '#34d399';
    headlineZh = `🚗 車門互動上車：已貼近車門觸發 △ 提示 → 長按 △ 開門入座（K6 鎖定視角防亂轉）${k6Suffix}`;
  } else if (lowLeaf.includes('paynspray') || lowLeaf.includes('menu') || lowTag.includes('paynspray') || lowTag.includes('sell_menu') || k6Stage === 'map_waypoint' || k6Stage === 'sell_car_menu' || s1St === 'map' || s1St === 'menu') {
    const isSell = lowLeaf.includes('sell') || lowTag.includes('sell_menu') || k6Stage === 'sell_car_menu';
    catZh = isSell ? '💰 噴漆店賣車' : '🗺️ 閉迴路地圖導航'; accent = '#38bdf8';
    const mNote = cmHas ? `選單視覺匹配 (${cmPct}%)` : (s1St === 'map' ? '全螢幕地圖已開啟' : '選單畫面辨識中');
    const actNote = btns.length
      ? (isSell ? `點按 [${btns.join('+')}] 確認賣車` : `點按 [${btns.join('+')}] 選取「🚗 載具 → 給點顏色噴漆店」`)
      : (lowTag.includes('wait') ? '等待 0.65s 選單游標穩定後執行下一步' : '自動導航標記「給點顏色噴漆店」');
    headlineZh = `${isSell ? '💰 噴漆店賣車選單' : '🗺️ 閉迴路地圖導航'}：${mNote} → ${actNote}${k6Suffix}`;
  } else if (s1St === 'on_foot' || lowLeaf.includes('steal_car') || lowLeaf.includes('approach') || k6Stage === 'on_foot') {
    if (extVeh) {
      const areaPct = Math.max(1, Math.round(Number(extVeh.w || 0.1) * Number(extVeh.h || 0.1) * 100));
      catZh = '🎯 步行鎖車'; accent = '#facc15';
      headlineZh = `🎯 步行鎖車接近：偵測前方車輛 (cx=${Number(extVeh.cx || 0.5).toFixed(2)}, 佔比 ${areaPct}%) → 對準車門前進 (LX=${fmtPct(lx)}, LY=${fmtPct(ly)})${k6Suffix}`;
    } else {
      catZh = '🚶 步行尋車'; accent = '#22d3ee';
      headlineZh = `🚶 步行尋車掃描：前方淨空 ${cClrPct}% × ${roadDesc} → 沿道路走廊推進搜尋可駕駛車輛 (LX=${fmtPct(lx)}, LY=${fmtPct(ly)})${k6Suffix}`;
    }
  } else if (d.safetyBrakeActive || lowTag.includes('stuck_rev') || (l2 > 0.25 && r2 < 0.08)) {
    catZh = '🚨 防撞/倒車脫困'; accent = '#ef4444';
    headlineZh = `🚨 走廊防撞脫困：前方淨空 ${cClrPct}% × 風險 ${Math.round(Number(d.riskProbCal || 0) * 100)}% → 煞車/倒車 L2=${Math.round(l2 * 100)}%、反打方向盤 LX=${fmtPct(lx)}${k6Suffix}`;
  } else {
    catZh = '🚗 三合一走廊巡航'; accent = '#22c55e';
    const gpsTxt = gps.hasAnyGps ? gps.gpsBadgeZh : '無導航沿路巡航';
    headlineZh = `🚗 三合一走廊巡航：前方淨空 ${cClrPct}% × ${roadDesc} × ${gpsTxt} → 方向盤 LX=${fmtPct(lx)}、油門 R2=${Math.round(r2 * 100)}%${k6Suffix}`;
  }

  return { catZh, headlineZh, sublineZh, accent, spd, gps };
}

function renderPs5LeaseBoard(ld) {
  if (!ld || !ld.ok) return;
  lastLeaseData = ld;
  const bar = document.getElementById('ps5LeaseBoard');
  const hEl = document.getElementById('leaseHolderPill');
  const qEl = document.getElementById('leaseQueuePill');
  const uEl = document.getElementById('leaseUtilPill');
  const isAct = ld.statusState === 'active_lease' || ld.statusState === 'boot_guard';
  if (bar) bar.classList.toggle('idle', !isAct);
  if (hEl) {
    hEl.textContent = ld.holderDisplayZh || '⚪ 沙盒空閒可租用';
    hEl.classList.toggle('idle', !isAct);
  }
  if (qEl) {
    const qCnt = Array.isArray(ld.queue) ? ld.queue.length : 0;
    qEl.textContent = ld.queueDisplayZh || '⏳ 排隊中: 無等待佇列 (0)';
    qEl.style.color = qCnt > 0 ? '#fde047' : '#94a3b8';
    qEl.style.borderColor = qCnt > 0 ? '#eab308' : '#263756';
  }
  if (uEl) {
    const st = ld.stats || {};
    const util = Number(st.sandboxUtilizationPct || 0).toFixed(0);
    const sess = Number(st.totalSessions || 0);
    const handoff = ld.lastHandoffZh ? ` · ${ld.lastHandoffZh}` : '';
    uEl.textContent = `沙盒利用率 ${util}% · 已交棒 ${sess} 輪${handoff}`;
  }
}

async function pollPs5Lease() {
  if (document.hidden) return;
  try {
    const r = await fetch('/api/v3/lease', { cache: 'no-store' });
    if (r.ok) {
      const j = await r.json();
      renderPs5LeaseBoard(j);
    }
  } catch (_) {}
}

const WEB_K6_STAGE_MASKS = {
  driving: { allowAxes: ['LX', 'R2', 'L2'], allowButtons: [] },
  on_foot: { allowAxes: ['LX', 'LY', 'RX≤0.45'], allowButtons: ['✕ cross'] },
  door_prompt_triangle: { allowAxes: [], allowButtons: ['△ triangle'] },
  qte_lockpick: { allowAxes: ['RX', 'RY'], allowButtons: [] },
  qte_mash_circle: { allowAxes: [], allowButtons: ['○ circle'] },
  qte_mash_square: { allowAxes: [], allowButtons: ['□ square'] },
  switch_seat: { allowAxes: [], allowButtons: ['◀ dpad_left', '▶ dpad_right'] },
  map_waypoint: { allowAxes: [], allowButtons: ['OPT', 'TOUCH', '▲▼◀▶', '✕', '○'] },
  sell_car_menu: { allowAxes: [], allowButtons: ['▼', '▲', '✕ cross', '○ circle'] }
};
const WEB_LOOPING_SFS = new Set(['main_loop', 'steal_and_sell_car', 'opt_a_toggle_shield', 'opt_a_driving_shield']);

const cVideo = document.getElementById('cVideo');
const iVideo = document.getElementById('iVideo');
const vBadge = document.getElementById('vBadge');
let h264Ac = null, h264Dec = null, pendingFrame = null, rafOn = false;
let fCnt = 0, fTs = performance.now();

const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function fmtPolar(x, y) {
  const fx = Number(x || 0), fy = Number(y || 0);
  const r = Math.min(1, Math.hypot(fx, fy));
  if (r < 0.03) return '中立';
  let deg = Math.round(Math.atan2(fx, fy) * 180 / Math.PI);
  if (deg < 0) deg += 360;
  return `${deg}° r=${r.toFixed(2)}`;
}

let heroBevHidden = false;
function isMobUnified() {
  return window.innerWidth <= 820;
}
function toggleMobMenu(ev) {
  if (ev) ev.stopPropagation();
  const dr = document.getElementById('mobMenuDrawer');
  if (dr) dr.classList.toggle('open');
}
function closeMobMenu() {
  const dr = document.getElementById('mobMenuDrawer');
  if (dr) dr.classList.remove('open');
}
document.addEventListener('click', (ev) => {
  const dr = document.getElementById('mobMenuDrawer');
  const btn = document.getElementById('mobMenuBtn');
  if (dr && dr.classList.contains('open') && !dr.contains(ev.target) && ev.target !== btn) {
    dr.classList.remove('open');
  }
});
function toggleMobPad() {
  const on = document.body.classList.toggle('mob-pad-open');
  const b = document.getElementById('mobMenuPadBtn');
  if (b) b.classList.toggle('on', on);
}
function toggleMobTileExpand(cardEl) {
  if (!isMobUnified() || !cardEl) return;
  const wasExpanded = cardEl.classList.contains('mob-expanded');
  ['mobTileDepth', 'mobTileSeg'].forEach(id => {
    const el = document.getElementById(id);
    if (el) {
      el.classList.remove('mob-expanded');
      const ic = el.querySelector('.mob-exp-ic');
      if (ic) ic.textContent = '⤢';
    }
  });
  if (!wasExpanded) {
    cardEl.classList.add('mob-expanded');
    const ic = cardEl.querySelector('.mob-exp-ic');
    if (ic) ic.textContent = '⤡';
  }
}
function postMobBevPreset(preset) {
  const heroFrame = document.getElementById('heroBev3dFrame');
  if (heroFrame && heroFrame.contentWindow) {
    heroFrame.contentWindow.postMessage({ type: 'bev3d_preset', preset }, window.location.origin);
  }
  const b3 = document.getElementById('mobBevBtn3d');
  const b2 = document.getElementById('mobBevBtn2d');
  if (b3) b3.classList.toggle('on', preset === 'follow' || preset === 'reset');
  if (b2) b2.classList.toggle('on', preset === 'top2d');
}
function syncBev3dIframes() {
  const heroFrame = document.getElementById('heroBev3dFrame');
  const tabFrame = document.getElementById('bev3dTabFrame');
  const mob = isMobUnified();
  const heroActive = mob ? true : ((curTab !== 'bev3d') && !heroBevHidden);
  const tabActive = !mob && (curTab === 'bev3d');
  if (heroFrame) {
    if (heroActive && !heroFrame.getAttribute('src')) {
      heroFrame.setAttribute('src', mob ? '/bev3d?embed=1&clean=1' : '/bev3d?embed=1&compact=1');
    }
    if (heroFrame.contentWindow && heroFrame.getAttribute('src')) {
      heroFrame.contentWindow.postMessage({ type: 'bev3d_vis', active: heroActive }, window.location.origin);
      heroFrame.contentWindow.postMessage({ type: 'bev3d_clean', clean: mob }, window.location.origin);
    }
  }
  if (tabFrame) {
    if (tabActive && !tabFrame.getAttribute('src')) tabFrame.setAttribute('src', '/bev3d?embed=1');
    if (tabFrame.contentWindow && tabFrame.getAttribute('src')) {
      tabFrame.contentWindow.postMessage({ type: 'bev3d_vis', active: tabActive }, window.location.origin);
    }
  }
}
function toggleHeroBev3d() {
  heroBevHidden = !heroBevHidden;
  const hg = document.getElementById('heroGrid');
  if (hg) hg.classList.toggle('bev-hidden', heroBevHidden);
  const btn = document.getElementById('bHeroBev');
  if (btn) {
    btn.classList.toggle('on', !heroBevHidden);
    btn.textContent = heroBevHidden ? '🧊 3D BEV: OFF' : '🧊 3D BEV: ON';
  }
  syncBev3dIframes();
}

function setTab(t) {
  curTab = t;
  const wrapEl = document.querySelector('.wrap');
  if (wrapEl) wrapEl.classList.toggle('wide-tree', t === 'tree' || t === 'bev3d');
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('on', b.dataset.t === t));
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('active', p.id === 'p-' + t));
  syncBev3dIframes();
  syncModelsPoll();
  fetchTabData();
  if (t === 'tree') {
    requestAnimationFrame(() => {
      drawWires();
      if (lastFsmLampsData) {
        renderWebCallGraphSVG(lastFsmLampsData);
        if (wcgState.zoomMode === 'fit') wcgFitToContainer();
      }
    });
  }
  if (t === 'xpu' && lastXpuData) requestAnimationFrame(() => drawXpuCanvas(lastXpuData));
}

function setXpuWin(sec) {
  xpuWindowSec = sec;
  document.querySelectorAll('.xpu-w').forEach(b => b.classList.toggle('on', Number(b.dataset.w) === sec));
  fetchXpuData();
}

function toggleXpuPause() {
  xpuPaused = !xpuPaused;
  const b = document.getElementById('bXpuPause');
  b.textContent = xpuPaused ? '▶ 繼續' : '⏸ 暫停';
  b.classList.toggle('on', xpuPaused);
}

function fmtClock(ep, withMs = false) {
  if (!ep) return '-';
  const d = new Date(ep * 1000);
  const base = d.toTimeString().slice(0, 8);
  return withMs ? `${base}.${String(d.getMilliseconds()).padStart(3, '0').slice(0, 2)}` : base;
}

function xpuColorOf(s) {
  if (s.overlap) return '#ef4444';
  if (s.skipped) return 'rgba(148,163,184,0.28)';
  const t = String(s.task || '').toLowerCase();
  if (s.lane === 'MEM') return '#fb923c';
  if (t.includes('h.264')) return '#38bdf8';
  if (t.includes('qwen') || t.includes('vlm')) return '#4ade80';
  if (t.includes('d1') || t.includes('jev')) return '#3b82f6';
  if (t.includes('s2') || t.includes('system')) return '#c084fc';
  if (t.includes('depth')) return '#a855f7';
  if (t.includes('yolo')) return '#818cf8';
  if (t.includes('ocr')) return '#f43f5e';
  if (t.includes('swift') || t.includes('s0') || t.includes('hud')) return '#22d3ee';
  return '#2dd4bf';
}

function drawXpuCanvas(ct) {
  const canvas = document.getElementById('xpuCanvas');
  if (!canvas || !ct) return;
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 40) return;
  const w = Math.floor(rect.width), h = 320;
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#070b14';
  ctx.fillRect(0, 0, w, h);

  const winSec = Number(ct.windowSec || xpuWindowSec || 10);
  const winStart = Number(ct.windowStartEpoch || ((Date.now() / 1000) - winSec));
  const lt = ct.latestTelemetry || {};
  const u = ct.utilizationPct || {};
  const padL = 78, padR = 12, padT = 12, padB = 26;
  const plotW = Math.max(120, w - padL - padR);
  const memLabel = Number(lt.memMB || 0) >= 1024 ? `${(Number(lt.memMB) / 1024).toFixed(2)}G` : `${Math.round(Number(lt.memMB || 0))}M`;
  const lanes = [
    { key:'CPU', label:'CPU', readout:`${Math.round(Number(lt.cpu >= 0 ? lt.cpu : (u.CPU || 0)))}%`, y: padT,       h: 66, tint:'rgba(34,211,238,0.06)', col:'#22d3ee' },
    { key:'GPU', label:'GPU', readout: (lt.gpu >= 0) ? `${Math.round(Number(lt.gpu))}%` : `${Math.round(Number(u.GPU || 0))}%`, y: padT + 72,  h: 72, tint:'rgba(74,222,128,0.06)', col:'#4ade80' },
    { key:'ANE', label:'ANE', readout: Number(lt.aneHz || 0) >= 0.1 ? `${Number(lt.aneHz).toFixed(1)}Hz` : '待機', y: padT + 150, h: 66, tint:'rgba(168,85,247,0.06)', col:'#a855f7' },
    { key:'MEM', label:'MEM', readout: memLabel, y: padT + 222, h: 52, tint:'rgba(251,146,60,0.06)', col:'#fb923c' }
  ];

  // Time grid & timestamps
  ctx.strokeStyle = '#1b263b';
  ctx.lineWidth = 1;
  ctx.font = '10px ui-monospace, monospace';
  ctx.fillStyle = '#94a3b8';
  const ticks = 5;
  const showMs = winSec <= 10;
  for (let i = 0; i <= ticks; i++) {
    const frac = i / ticks;
    const x = padL + frac * plotW;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
    const lbl = fmtClock(winStart + frac * winSec, showMs);
    ctx.fillText(lbl, Math.min(w - (showMs ? 64 : 52), Math.max(padL, x - 24)), h - 8);
  }

  // Group spans per lane and compute sub-row stacking (Perfetto style: overlapping tasks stack cleanly)
  const spans = ct.spans || [];
  const laneSpans = { CPU:[], GPU:[], ANE:[], MEM:[] };
  spans.forEach(s => { if (laneSpans[s.lane]) laneSpans[s.lane].push(s); });

  lastXpuBoxes = [];
  lanes.forEach(ln => {
    const list = laneSpans[ln.key] || [];
    const hasActive = list.some(s => !s.skipped);
    // Lane box
    ctx.fillStyle = ln.tint;
    ctx.fillRect(padL, ln.y, plotW, ln.h);
    ctx.strokeStyle = 'rgba(51,65,85,0.45)';
    ctx.strokeRect(padL, ln.y, plotW, ln.h);

    // Left lane header (dot + name + live readout)
    ctx.fillStyle = hasActive ? ln.col : '#475569';
    ctx.beginPath(); ctx.arc(11, ln.y + 22, 3.2, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#f1f5f9';
    ctx.font = 'bold 11px ui-monospace, monospace';
    ctx.fillText(ln.label, 19, ln.y + 26);
    ctx.fillStyle = ln.col;
    ctx.font = 'bold 10px ui-monospace, monospace';
    ctx.fillText(ln.readout, 19, ln.y + 42);

    if (!list.length) {
      ctx.fillStyle = '#475569';
      ctx.font = '10.5px ui-monospace, monospace';
      ctx.fillText('待機中（此時間區間無任務）', padL + 10, ln.y + ln.h / 2 + 4);
      return;
    }

    // Separate high-frequency H.264 pulses to bottom sub-strip on GPU lane, and stack all decision/model workloads cleanly
    const videoPulses = list.filter(s => s.task === 'H.264 解碼');
    const mainWorkloads = list.filter(s => s.task !== 'H.264 解碼');

    const hasVideoRow = ln.key === 'GPU' && videoPulses.length > 0;
    const videoRowH = hasVideoRow ? 18 : 0;
    const mainAreaH = ln.h - videoRowH - 6;

    if (hasVideoRow) {
      const vy = ln.y + ln.h - videoRowH - 2;
      ctx.fillStyle = 'rgba(56,189,248,0.10)';
      ctx.fillRect(padL + 1, vy, plotW - 2, videoRowH - 1);
      videoPulses.forEach(s => {
        const x1 = padL + Math.max(0, Math.min(1, Number(s.relStartSec || 0) / winSec)) * plotW;
        const bw = Math.max(2.0, (Number(s.durMs || 0) / (winSec * 1000)) * plotW);
        ctx.fillStyle = 'rgba(56,189,248,0.72)';
        ctx.fillRect(x1, vy + 2, bw, videoRowH - 5);
        lastXpuBoxes.push({ x1, x2: x1 + Math.max(6, bw), y1: vy, y2: vy + videoRowH, s });
      });
      ctx.fillStyle = '#bae6fd';
      ctx.font = 'bold 9.5px ui-monospace, monospace';
      ctx.fillText('H.264 解碼 (VideoToolbox GPU)', padL + 6, vy + 12);
    }

    // Assign sub-rows (up to 3 rows) for non-H264 workload blocks so concurrent tasks NEVER overlap invisibly
    const rowEnds = [-1, -1, -1];
    const placed = [];
    let maxRowUsed = 0;
    mainWorkloads.forEach(s => {
      const x1 = padL + Math.max(0, Math.min(1, Number(s.relStartSec || 0) / winSec)) * plotW;
      const rawW = (Number(s.durMs || 0) / (winSec * 1000)) * plotW;
      const bw = Math.max(s.skipped ? 2 : 6, rawW);
      let row = 0;
      for (let r = 0; r < 3; r++) {
        if (x1 >= rowEnds[r] + 1) { row = r; break; }
        row = r;
      }
      rowEnds[row] = Math.max(rowEnds[row], x1 + bw);
      if (row > maxRowUsed) maxRowUsed = row;
      placed.push({ s, x1, bw, row });
    });

    const numRows = maxRowUsed + 1;
    const rowH = Math.max(15, Math.floor((mainAreaH - (numRows - 1) * 3) / numRows));
    placed.forEach(p => {
      const by = ln.y + 4 + p.row * (rowH + 3);
      const col = xpuColorOf(p.s);
      ctx.fillStyle = col;
      ctx.globalAlpha = p.s.skipped ? 0.35 : 0.84;
      ctx.fillRect(p.x1, by, p.bw, rowH);
      ctx.globalAlpha = 1.0;
      if (p.s.overlap) {
        ctx.strokeStyle = '#fecaca';
        ctx.lineWidth = 1.2;
        ctx.strokeRect(p.x1, by, p.bw, rowH);
      }
      lastXpuBoxes.push({ x1: p.x1, x2: p.x1 + Math.max(8, p.bw), y1: by, y2: by + rowH, s: p.s });

      // Print task name directly inside the workload block whenever it fits!
      if (!p.s.skipped && p.bw >= 34) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(p.x1 + 2, by, p.bw - 4, rowH);
        ctx.clip();
        ctx.fillStyle = '#06101c';
        ctx.font = 'bold 9.5px ui-monospace, monospace';
        const lbl = p.bw >= 92 ? `${p.s.task} (${p.s.durMs}ms)` : String(p.s.task || '');
        ctx.fillText(lbl, p.x1 + 4, by + Math.min(rowH - 4, 12));
        ctx.restore();
      }
    });
  });

  // Crosshair vertical line
  if (xpuHoverX >= padL && xpuHoverX <= padL + plotW) {
    ctx.strokeStyle = 'rgba(255,255,255,0.65)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(xpuHoverX, padT); ctx.lineTo(xpuHoverX, h - padB); ctx.stroke();
    ctx.setLineDash([]);
  }
}

function colorByKey(key) {
  const map = {
    s0:'#22d3ee', rec:'#f472b6', web:'#2dd4bf', video:'#38bdf8',
    jev:'#3b82f6', vlm:'#4ade80', s2:'#c084fc', depth:'#a855f7',
    yolo:'#818cf8', ocr:'#f43f5e', mem:'#fb923c', other:'#64748b'
  };
  return map[key] || '#22d3ee';
}

function fmtMB(mb) {
  const n = Number(mb || 0);
  return n >= 1024 ? `${(n / 1024).toFixed(2)} GB` : `${Math.round(n)} MB`;
}

function setXpuHover(txt) {
  const el = document.getElementById('xpuHover');
  if (el && txt) el.textContent = txt;
}

function renderStacked60fAndMem(ct) {
  const stacked = ct.stacked60f || {};
  const grid = document.getElementById('xpuStackedGrid');
  if (grid) {
    const laneMeta = [
      { key:'ANE', title:'ANE 神經引擎 (過去5s)', tint:'#a855f7' },
      { key:'CPU', title:'CPU 處理器 (過去5s)', tint:'#22d3ee' },
      { key:'GPU', title:'GPU Metal (過去5s)', tint:'#4ade80' }
    ];
    const html = laneMeta.map(lm => {
      const entry = (stacked['5s'] && stacked['5s'][lm.key]) ? stacked['5s'][lm.key] : { totalPct: 0, totalMsPer60f: 0, segments: [] };
      const tot = Number(entry.totalPct || 0);
      const scaleMax = Math.max(100, tot);
      const segs = (entry.segments || []).map(seg => {
        const wPct = Math.max(2, (Number(seg.pct || 0) / scaleMax) * 100);
        const col = colorByKey(seg.colorKey);
        const lbl = wPct >= 11 ? `${esc(seg.task)} ${Number(seg.pct || 0).toFixed(1)}%` : '';
        return `<div class="stk-seg" style="width:${wPct.toFixed(2)}%;background:${col};" data-det="${esc(seg.detail)}" onmouseenter="setXpuHover(this.dataset.det)" onclick="setXpuHover(this.dataset.det)">${lbl}</div>`;
      }).join('');
      const pctCol = tot >= 95 ? '#f87171' : (tot >= 75 ? '#fb923c' : lm.tint);
      return `<div class="stk-card" style="padding:6px 8px;">
        <div class="stk-row">
          <span class="stk-wlbl mono" style="width:40px;color:${lm.tint};font-weight:900;">${lm.key}</span>
          <div class="stk-bar" style="height:22px;">${segs || '<span class="mono" style="font-size:10px;color:#475569;padding:3px 7px;">待機 0%</span>'}</div>
          <span class="stk-pct mono" style="color:${pctCol};width:44px;">${tot > 0.1 ? tot.toFixed(1) + '%' : '0%'}</span>
        </div>
      </div>`;
    }).join('');
    if (grid.dataset.h !== html) { grid.dataset.h = html; grid.innerHTML = html; }
  }

  const mc = ct.memoryComposition || {};
  const comps = mc.components || [];
  const totEl = document.getElementById('xpuMemTotal');
  if (totEl) {
    totEl.textContent = `AI 總計 ${fmtMB(mc.aiStackTotalMB || 0)} / 系統 ${Number(mc.systemTotalGB || 0).toFixed(0)} GB`;
  }
  const barEl = document.getElementById('xpuMemBar');
  const legEl = document.getElementById('xpuMemLegend');
  if (barEl && legEl) {
    const barHtml = comps.map(c => {
      const pct = Math.max(2, Number(c.shareOfAIPct || 0));
      const col = colorByKey(c.colorKey);
      const lbl = pct >= 12 ? `${esc(c.label)} ${fmtMB(c.mb)}` : '';
      return `<div class="stk-seg" style="width:${pct.toFixed(2)}%;background:${col};" data-det="${esc(c.detail)}" onmouseenter="setXpuHover(this.dataset.det)" onclick="setXpuHover(this.dataset.det)">${lbl}</div>`;
    }).join('') || '<span class="mono" style="font-size:10.5px;color:#475569;padding:4px 8px;">尚無記憶體組成資料</span>';
    const legHtml = comps.map(c =>
      `<span style="cursor:pointer;" data-det="${esc(c.detail)}" onclick="setXpuHover(this.dataset.det)"><i class="mem-dot" style="background:${colorByKey(c.colorKey)}"></i><b>${esc(c.label)}</b> ${fmtMB(c.mb)} (${Number(c.shareOfAIPct || 0).toFixed(0)}%)</span>`
    ).join('') || '等待取樣...';
    if (barEl.dataset.h !== barHtml) { barEl.dataset.h = barHtml; barEl.innerHTML = barHtml; }
    if (legEl.dataset.h !== legHtml) { legEl.dataset.h = legHtml; legEl.innerHTML = legHtml; }
  }
}

function renderXpuLiveStrip(ct) {
  const bar = document.getElementById('xpuAlwaysStrip');
  if (!bar) return;
  bar.classList.toggle('paused', !xpuDefaultOn || xpuPaused);
  const lt = (ct && ct.latestTelemetry) || {};
  const u = (ct && ct.utilizationPct) || {};
  const stk5 = (ct && ct.stacked60f && ct.stacked60f['5s']) || {};
  const mc = (ct && ct.memoryComposition) || {};

  const cpuPct = Math.max(0, Math.min(100, Number(lt.cpu >= 0 ? lt.cpu : ((stk5.CPU && stk5.CPU.totalPct) || u.CPU || 0))));
  const gpuRaw = Number(lt.gpu >= 0 ? lt.gpu : ((stk5.GPU && stk5.GPU.totalPct) || u.GPU || 0));
  const gpuPct = Math.max(0, Math.min(100, gpuRaw));
  const anePct = Math.max(0, Math.min(100, Number((stk5.ANE && stk5.ANE.totalPct) || u.ANE || 0)));

  const vMs = lastV22Data ? Number(lastV22Data.visionMs || 0) : 0;
  const wMs = lastV22Data ? Number(lastV22Data.wmMs || 0) : 0;
  const aneMs = lastV22Data ? Number(lastV22Data.aneMs || (vMs + wMs)) : 0;
  const aneHz = Number(lt.aneHz || (aneMs > 0.2 ? (1000 / aneMs) : 0));

  const elCpu = document.getElementById('xpuStripCpu');
  const bCpu = document.getElementById('xpuBarCpu');
  if (elCpu) elCpu.textContent = `${Math.round(cpuPct)}%`;
  if (bCpu) bCpu.style.width = `${cpuPct.toFixed(0)}%`;

  const elGpu = document.getElementById('xpuStripGpu');
  const bGpu = document.getElementById('xpuBarGpu');
  if (elGpu) elGpu.textContent = `${Math.round(gpuPct)}%`;
  if (bGpu) bGpu.style.width = `${gpuPct.toFixed(0)}%`;

  const elAne = document.getElementById('xpuStripAne');
  const bAne = document.getElementById('xpuBarAne');
  if (elAne) {
    elAne.textContent = aneMs > 0.1
      ? `${aneMs.toFixed(1)}ms (${Math.round(aneHz)}Hz)`
      : (aneHz >= 0.1 ? `${aneHz.toFixed(1)}Hz (${anePct.toFixed(0)}%)` : `${anePct.toFixed(0)}%`);
  }
  if (bAne) bAne.style.width = `${Math.max(anePct, aneMs > 0.1 ? Math.min(100, aneMs * 5) : 0).toFixed(0)}%`;

  const elFps = document.getElementById('xpuStripFps');
  if (elFps) {
    const vFps = Number(lite.videoFPS || 0);
    const aFps = Number(lite.aiFPS || 0);
    const gapTxt = lt.gapMs ? ` · ${lt.gapMs}ms` : '';
    elFps.textContent = `${vFps} / AI ${aFps}${gapTxt}`;
  }

  const elRam = document.getElementById('xpuStripRam');
  if (elRam) {
    const aiMb = Number(mc.aiStackTotalMB || lt.memMB || 0);
    const sysGb = Number(mc.systemTotalGB || 0);
    elRam.textContent = aiMb > 0
      ? (sysGb > 0 ? `${fmtMB(aiMb)} / ${sysGb.toFixed(0)}G` : fmtMB(aiMb))
      : '-- MB';
  }
}

function toggleXpuDefaultOn() {
  xpuDefaultOn = !xpuDefaultOn;
  const btn = document.getElementById('btnXpuDefault');
  if (btn) {
    btn.textContent = xpuDefaultOn ? '⚡ 監控: ON' : '⏸ 監控: 暫停';
    btn.classList.toggle('on', xpuDefaultOn);
  }
  renderXpuLiveStrip(lastXpuData);
  if (xpuDefaultOn) fetchXpuData();
}

function renderXpuUI(ct) {
  if (!ct) return;
  lastXpuData = ct;
  renderXpuLiveStrip(ct);
  const lt = ct.latestTelemetry || {};
  const pill = document.getElementById('xpuAlertPill');
  if (pill) {
    pill.textContent = `過去5s • 幀距 ${lt.gapMs || 0}ms • H264 ${lt.h264Ms || 0}ms`;
    pill.style.color = (lt.gapMs || 0) >= 40 ? '#f87171' : '#4ade80';
  }
  renderStacked60fAndMem(ct);

  const winSec = Math.max(1, Number(ct.windowSec || 5));
  const stats = ct.taskStats || [];
  const laneBg = { GPU:'#4ade80', ANE:'#a855f7', CPU:'#22d3ee', MEM:'#fb923c' };
  document.getElementById('xpuTaskBody').innerHTML = stats.length
    ? stats.map(st => {
        const fps = (Number(st.count || 0) / winSec).toFixed(1);
        return `<tr>
          <td><span class="lane-tag" style="background:${laneBg[st.lane] || '#94a3b8'}">${esc(st.lane)}</span></td>
          <td style="color:#f8fafc;font-weight:700;">${esc(st.task)}</td>
          <td><b style="color:var(--cyan);">${Math.round(st.totalMs)}ms</b> <span style="color:#94a3b8;">(${st.sharePct}%)</span></td>
          <td>${st.count}</td>
          <td style="color:#4ade80;font-weight:700;">${fps} FPS</td>
          <td style="color:#fde047;">${st.avgMs}ms</td>
        </tr>`;
      }).join('')
    : `<tr><td colspan="6" style="color:#fbbf24;padding:8px;">目前過去 5s 無推論模組執行 <button class="ok" style="padding:2px 8px;font-size:10.5px;margin-left:8px;" onclick="act('set_fsd_hud',{enabled:true});setTimeout(fetchXpuData,800);">👁️ 啟動模型預覽</button></td></tr>`;
}

let xpuFetchBusy = false;
async function fetchXpuData() {
  if (xpuFetchBusy || document.hidden || xpuPaused) return;
  if (!xpuDefaultOn && curTab !== 'xpu') return;
  xpuFetchBusy = true;
  try {
    const r = await fetch(`/api/compute_timeline?window=5`, { cache: 'no-store' });
    if (r.ok) {
      const ct = await r.json();
      renderXpuUI(ct);
    }
  } catch (_) {
  } finally {
    xpuFetchBusy = false;
  }
}

(function bindXpuInspect() {
  const c = document.getElementById('xpuCanvas');
  if (!c) return;
  const onInspect = (evt) => {
    const rect = c.getBoundingClientRect();
    const mx = evt.clientX - rect.left;
    const my = evt.clientY - rect.top;
    xpuHoverX = mx;
    if (lastXpuData) drawXpuCanvas(lastXpuData);
    const el = document.getElementById('xpuHover');
    if (!el || !lastXpuData) return;

    // 1. Direct block hit -> show exact task & description
    const hit = lastXpuBoxes.slice().reverse().find(b => mx >= b.x1 && mx <= b.x2 && my >= b.y1 && my <= b.y2);
    if (hit) {
      const s = hit.s;
      el.textContent = `[${s.lane}] ${s.detail || s.task} | ${fmtClock(s.startEpoch, true)} ~ ${fmtClock((s.startEpoch || 0) + (s.durMs / 1000), true)} | 耗時 ${s.durMs}ms${s.overlap ? ' ⚠️ 搶佔/掉幀' : (s.skipped ? ' (智慧略過)' : '')}`;
      return;
    }

    // 2. Otherwise show ALL tasks executing at that exact time slice across CPU/GPU/ANE/MEM!
    const winSec = Number(lastXpuData.windowSec || xpuWindowSec || 10);
    const frac = Math.max(0, Math.min(1, (mx - 78) / Math.max(120, rect.width - 90)));
    const targetEp = (lastXpuData.windowStartEpoch || 0) + frac * winSec;
    const atSlice = lastXpuBoxes.filter(b => mx >= b.x1 - 2 && mx <= b.x2 + 2).map(b => `[${b.s.lane}] ${b.s.task}(${b.s.durMs}ms)`);
    const uniq = Array.from(new Set(atSlice));
    el.textContent = uniq.length
      ? `⏱ ${fmtClock(targetEp, true)} 正在執行：${uniq.join(' ｜ ')}`
      : `⏱ ${fmtClock(targetEp, true)} — 此時刻各硬體泳道待機中`;
  };
  c.addEventListener('pointermove', onInspect);
  c.addEventListener('pointerdown', onInspect);
  c.addEventListener('pointerleave', () => { xpuHoverX = -1; if (lastXpuData) drawXpuCanvas(lastXpuData); });
})();

function toggleCompact() {
  treeCompact = !treeCompact;
  document.getElementById('bCompact').classList.toggle('on', treeCompact);
  document.getElementById('gwTreeVp').classList.toggle('compact', treeCompact);
  requestAnimationFrame(drawWires);
}

function cycleWires() {
  wireMode = wireMode === 'active' ? 'all' : (wireMode === 'all' ? 'off' : 'active');
  const b = document.getElementById('bWires');
  b.textContent = '🔌 動態連線: ' + (wireMode === 'active' ? '啟用' : (wireMode === 'all' ? '全部' : '關閉'));
  b.classList.toggle('on', wireMode !== 'off');
  requestAnimationFrame(drawWires);
}

function toggleVideo() {
  videoHidden = !videoHidden;
  document.getElementById('vbox').style.display = videoHidden ? 'none' : 'flex';
  document.getElementById('bVis').textContent = videoHidden ? '👁 顯示畫面' : '👁 隱藏畫面';
  syncVideo();
}

function toggleMode() {
  streamMode = (streamMode === 'h264') ? 'mjpg' : 'h264';
  document.getElementById('bMode').textContent = streamMode === 'h264' ? '⚡ H.264 60fps' : '🖼️ MJPEG';
  stopAllVideo();
  syncVideo();
}

const frameQueue = [];
let rafPendingSince = 0;
let h264PausedByOcclusion = false;
let ovDepthBmp = null;
let ovSemBmp = null;

function closeOverlayBitmaps() {
  if (ovDepthBmp) { try { ovDepthBmp.close(); } catch (_) {} ovDepthBmp = null; }
  if (ovSemBmp) { try { ovSemBmp.close(); } catch (_) {} ovSemBmp = null; }
}

function stopAllVideo() {
  if (h264Ac) {
    try {
      h264Ac.onmessage = null;
      h264Ac.onerror = null;
      h264Ac.onclose = null;
      if (h264Ac.close) h264Ac.close();
      else if (h264Ac.abort) h264Ac.abort();
    } catch (_) {}
    h264Ac = null;
  }
  if (h264Dec) {
    try { if (h264Dec.state !== 'closed') h264Dec.reset(); } catch (_) {}
    try { if (h264Dec.state !== 'closed') h264Dec.close(); } catch (_) {}
    h264Dec = null;
  }
  if (pendingFrame) { try { pendingFrame.close(); } catch (_) {} pendingFrame = null; }
  while (frameQueue.length) { try { frameQueue.shift().close(); } catch (_) {} }
  rafOn = false;
  rafPendingSince = 0;
  iVideo.removeAttribute('src');
  iVideo.style.display = 'none';
  cVideo.style.display = 'none';
}

let cVideoCtx = null;
function paintFrame() {
  rafOn = false;
  rafPendingSince = 0;
  const f = frameQueue.shift();
  if (!f) return;
  if (document.hidden || videoHidden) { try { f.close(); } catch (_) {} return; }
  if (cVideo.width !== f.displayWidth || cVideo.height !== f.displayHeight) {
    cVideo.width = f.displayWidth;
    cVideo.height = f.displayHeight;
    cVideoCtx = cVideo.getContext('2d', { alpha: false, desynchronized: true });
  }
  if (!cVideoCtx) cVideoCtx = cVideo.getContext('2d', { alpha: false, desynchronized: true });
  if (cVideo.style.display !== 'block') {
    cVideo.style.display = 'block';
    iVideo.style.display = 'none';
  }
  cVideoCtx.drawImage(f, 0, 0);
  f.close();
  fCnt++;
  const now = performance.now();
  if (now - fTs >= 1000) {
    vBadge.textContent = `⚡ H.264 ${Math.round(fCnt * 1000 / (now - fTs))} fps`;
    fCnt = 0; fTs = now;
  }
  if (frameQueue.length > 0 && !rafOn) {
    rafOn = true;
    rafPendingSince = now;
    requestAnimationFrame(paintFrame);
  }
}

function wakeFromOcclusion() {
  if (!h264PausedByOcclusion) return;
  h264PausedByOcclusion = false;
  syncVideo();
  syncModelsPoll();
}

async function startH264() {
  if (h264Ac || h264PausedByOcclusion) return;
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/h264`);
  ws.binaryType = 'arraybuffer';
  h264Ac = ws;
  vBadge.textContent = '⚡ 連線 WebSocket H.264...';
  let waitKey = true, tsUs = 0;
  let lastPaintTs = performance.now();
  const stallWatch = setInterval(() => {
    if (h264Ac !== ws) { clearInterval(stallWatch); return; }
    const now = performance.now();
    // Guard against Electron/Chromium occluded-window rAF suspension (prevents VideoDecoder/Mach-port leak storm!)
    if (rafOn && rafPendingSince > 0 && (now - rafPendingSince) > 500) {
      clearInterval(stallWatch);
      h264PausedByOcclusion = true;
      stopAllVideo();
      stopV22ImgLoops();
      vBadge.textContent = '⏸ 背景省電休眠中';
      requestAnimationFrame(wakeFromOcclusion);
      return;
    }
    if (!document.hidden && !videoHidden && lite.connected && (now - lastPaintTs) > 3500) {
      clearInterval(stallWatch);
      vBadge.textContent = '⚡ 重連 H.264 關鍵幀...';
      stopAllVideo();
      setTimeout(syncVideo, 250);
    }
  }, 1500);

  ws.onmessage = (ev) => {
    if (h264Ac !== ws) return;
    if (typeof ev.data === 'string') {
      try {
        const meta = JSON.parse(ev.data);
        const dec = new VideoDecoder({
          output: (f) => {
            if (document.hidden || videoHidden || h264Ac !== ws) {
              try { f.close(); } catch (_) {}
              return;
            }
            const now = performance.now();
            lastPaintTs = now;
            if (rafOn && rafPendingSince > 0 && (now - rafPendingSince) > 450) {
              try { f.close(); } catch (_) {}
              return;
            }
            while (frameQueue.length >= 2) { try { frameQueue.shift().close(); } catch (_) {} }
            frameQueue.push(f);
            if (!rafOn) {
              rafOn = true;
              rafPendingSince = now;
              requestAnimationFrame(paintFrame);
            }
          },
          error: () => { clearInterval(stallWatch); streamMode = 'mjpg'; stopAllVideo(); syncVideo(); }
        });
        dec.configure({ codec: meta.codec || 'avc1.4d4020', optimizeForLatency: true, hardwareAcceleration: 'prefer-hardware' });
        h264Dec = dec;
      } catch (_) { clearInterval(stallWatch); streamMode = 'mjpg'; stopAllVideo(); syncVideo(); }
      return;
    }
    if (!h264Dec || h264Dec.state !== 'configured') return;
    const arr = new Uint8Array(ev.data);
    if (arr.length < 2) return;
    const isKey = arr[0] === 1;
    if (waitKey) { if (!isKey) return; waitKey = false; }
    // Never silently drop a mid-GOP P-frame (which corrupts H.264 reference chain); only resync on extreme backlog!
    if (h264Dec.decodeQueueSize > 30 && !isKey) {
      clearInterval(stallWatch);
      stopAllVideo();
      setTimeout(syncVideo, 150);
      return;
    }
    tsUs += 16667;
    h264Dec.decode(new EncodedVideoChunk({ type: isKey ? 'key' : 'delta', timestamp: tsUs, data: arr.subarray(1) }));
  };
  ws.onerror = () => { clearInterval(stallWatch); if (h264Ac === ws) { stopAllVideo(); vBadge.textContent = '重連中...'; setTimeout(syncVideo, 1000); } };
  ws.onclose = () => { clearInterval(stallWatch); if (h264Ac === ws) { h264Ac = null; vBadge.textContent = '重連中...'; setTimeout(syncVideo, 1000); } };
}

function syncVideo() {
  const want = !document.hidden && !videoHidden && !h264PausedByOcclusion && lite.connected && lite.webLiveEnabled !== false;
  if (!want) {
    stopAllVideo();
    if (!h264PausedByOcclusion) vBadge.textContent = lite.connected ? '畫面已隱藏' : '等待 PS5 連線';
    return;
  }
  if (streamMode === 'h264') {
    startH264();
  } else if (!iVideo.src) {
    cVideo.style.display = 'none';
    iVideo.style.display = 'block';
    iVideo.src = '/api/stream.mjpg?t=' + Date.now();
    vBadge.textContent = '🖼️ MJPEG';
  }
}

/* High-Precision Live FSD / V3 AR Overlay on Game Screen */
const cFsdHud = document.getElementById('cFsdHud');
let fsdHudUserPref = null;
let videoArOn = false;
let v3OverlayOn = false;
let percRow1Collapsed = false;
const v3OverlayLayers = { depth: true, sem: true, nav: true };
let fsdHudTimer = null;
let fsdBusy = false;

function toggleVideoAr() {
  videoArOn = !videoArOn;
  updateFsdButton();
}

function toggleV3Overlay() {
  v3OverlayOn = !v3OverlayOn;
  if (v3OverlayOn) {
    percRow1Collapsed = true; // Auto-collapse Depth/SemSeg/Traj row when fusing onto game screen!
  }
  syncPercOverlayUI();
  updateFsdButton();
  syncModelsPoll();
  if (v3OverlayOn && lastV22Data) drawV3VideoOverlay(lastV22Data);
  if (!v3OverlayOn) {
    closeOverlayBitmaps();
    const ctx = cFsdHud ? cFsdHud.getContext('2d') : null;
    if (ctx) ctx.clearRect(0, 0, cFsdHud.width, cFsdHud.height);
  }
}

function toggleV3OverlayLayer(k) {
  v3OverlayLayers[k] = !v3OverlayLayers[k];
  syncPercOverlayUI();
  if (v3OverlayOn && lastV22Data) drawV3VideoOverlay(lastV22Data);
}

function togglePercRow1() {
  percRow1Collapsed = !percRow1Collapsed;
  syncPercOverlayUI();
  syncModelsPoll();
}

function syncPercOverlayUI() {
  const row1 = document.getElementById('mPercRow1');
  if (row1) row1.style.display = percRow1Collapsed ? 'none' : 'grid';
  const btnT = document.getElementById('btnToggleRow1');
  if (btnT) btnT.textContent = percRow1Collapsed ? '▼ 展開' : '▲ 收合';
  const btnO = document.getElementById('btnOverlayV3');
  if (btnO) {
    btnO.textContent = v3OverlayOn ? '🎨 疊加到圖層: ON' : '🎨 疊加到圖層';
    btnO.classList.toggle('on', v3OverlayOn);
  }
  const chips = document.getElementById('ovLayerChips');
  if (chips) chips.style.display = v3OverlayOn ? 'inline-flex' : 'none';
  const cd = document.getElementById('chipOvDepth');
  const cs = document.getElementById('chipOvSem');
  const cn = document.getElementById('chipOvNav');
  if (cd) cd.classList.toggle('on', v3OverlayLayers.depth);
  if (cs) cs.classList.toggle('on', v3OverlayLayers.sem);
  if (cn) cn.classList.toggle('on', v3OverlayLayers.nav);
}

// Zero-allocation reusable offscreen canvases for 128x72 depth-fog & borderless semantic color layers
const _SEG_W = 128, _SEG_H = 72;
const _segReadCv = document.createElement('canvas');
_segReadCv.width = _SEG_W; _segReadCv.height = _SEG_H;
const _segReadCtx = _segReadCv.getContext('2d', { willReadFrequently: true });
const _segMaskCv = document.createElement('canvas');
_segMaskCv.width = _SEG_W; _segMaskCv.height = _SEG_H;
const _segMaskCtx = _segMaskCv.getContext('2d');
const _depReadCv = document.createElement('canvas');
_depReadCv.width = _SEG_W; _depReadCv.height = _SEG_H;
const _depReadCtx = _depReadCv.getContext('2d', { willReadFrequently: true });
const _depFogCv = document.createElement('canvas');
_depFogCv.width = _SEG_W; _depFogCv.height = _SEG_H;
const _depFogCtx = _depFogCv.getContext('2d');
const _segClsBuf = new Uint8Array(_SEG_W * _SEG_H);
const _segCompBuf = new Int16Array(_SEG_W * _SEG_H);
const _segQueue = new Int32Array(_SEG_W * _SEG_H);
const _depNearBuf = new Float32Array(_SEG_W * _SEG_H); // 1.0 = nearest, 0.0 = deepest/farthest

// Exact 8-class SemSeg RGB LUT from WorldModelV3Pipeline.swift
const _SEM_LUT = [
  [72, 76, 88],     // 0: other
  [105, 188, 240],  // 1: sky
  [146, 82, 184],   // 2: road
  [32, 168, 245],   // 3: vehicle
  [134, 118, 108],  // 4: wall/bldg
  [74, 178, 86],    // 5: vegetation
  [36, 186, 224],   // 6: water
  [238, 66, 82]     // 7: person
];

// High-separation vivid fill colors (borderless pixel fills — zero outline clutter)
const _SEM_VIVID_FILL = {
  2: [168,  85, 247,  96], // Road: vivid violet
  3: [ 14, 165, 233, 152], // Vehicle: bright sky-azure
  5: [ 34, 197,  94, 104], // Vegetation: vivid emerald
  6: [  6, 182, 212, 148], // Water: electric cyan
  7: [244,  63,  94, 160]  // Person: vivid coral-rose
};

// Exact 32-step Turbo LUT matching WorldModelV3Pipeline.swift::turboRGBLUT (t=0 far/deep -> t=1 near)
const _TURBO_32 = (() => {
  const stops = [
    [0.000,  48,  18,  59],
    [0.125,  70,  98, 216],
    [0.250,  53, 171, 248],
    [0.375,  27, 229, 181],
    [0.500, 116, 254,  93],
    [0.625, 201, 239,  52],
    [0.750, 251, 185,  56],
    [0.875, 245, 105,  24],
    [1.000, 122,   4,   3]
  ];
  const out = [];
  for (let i = 0; i < 32; i++) {
    const t = i / 31;
    let lo = stops[0], hi = stops[stops.length - 1];
    for (let s = 0; s < stops.length - 1; s++) {
      if (t >= stops[s][0] && t <= stops[s + 1][0]) { lo = stops[s]; hi = stops[s + 1]; break; }
    }
    const f = Math.max(0, Math.min(1, (t - lo[0]) / Math.max(1e-6, hi[0] - lo[0])));
    out.push([
      Math.round(lo[1] + (hi[1] - lo[1]) * f),
      Math.round(lo[2] + (hi[2] - lo[2]) * f),
      Math.round(lo[3] + (hi[3] - lo[3]) * f)
    ]);
  }
  return out;
})();

const _DET_ZH = {
  vehicle: { name: '🚗 車輛', rgb: [14, 165, 233], hex: '#0ea5e9', semCls: 3 },
  person:  { name: '🚶 行人', rgb: [244, 63, 94],  hex: '#f43f5e', semCls: 7 },
  prop:    { name: '📦 物件', rgb: [250, 204, 21], hex: '#facc15', semCls: -1 },
  door:    { name: '🚪 車門', rgb: [16, 185, 129], hex: '#10b981', semCls: -1 },
  obstacle:{ name: '🚧 障礙', rgb: [249, 115, 22], hex: '#f97316', semCls: -1 },
  target:  { name: '🎯 目標', rgb: [192, 132, 252], hex: '#c084fc', semCls: -1 }
};

function _isDetEgo(det, s1State) {
  if (!det) return false;
  if (det.isEgo) return true;
  const lbl = String(det.label || '').toLowerCase();
  const cx = Number(det.cx || 0.5), cy = Number(det.cy || 0.5);
  const w = Number(det.w || 0), h = Number(det.h || 0);
  if (s1State === 'in_vehicle') {
    return lbl === 'vehicle' && cx >= 0.34 && cx <= 0.66 && cy >= 0.60 && (w * h) >= 0.075;
  }
  return lbl === 'person' && cx >= 0.30 && cx <= 0.68 && cy >= 0.42 && cy <= 0.92 && h >= 0.18;
}

// Decode live 128x72 Turbo Depth JPEG into exact per-pixel nearness [0..1] (1=near, 0=deep/far)
function _decodeDepthNearness() {
  if (!ovDepthBmp) return false;
  _depReadCtx.drawImage(ovDepthBmp, 0, 0, _SEG_W, _SEG_H);
  const dPx = _depReadCtx.getImageData(0, 0, _SEG_W, _SEG_H).data;
  const total = _SEG_W * _SEG_H;
  for (let i = 0; i < total; i++) {
    const p = i << 2;
    const r = dPx[p], g = dPx[p + 1], b = dPx[p + 2];
    let bestK = 0, bestD = 1e9;
    for (let k = 0; k < 32; k++) {
      const dr = r - _TURBO_32[k][0];
      const dg = g - _TURBO_32[k][1];
      const db = b - _TURBO_32[k][2];
      const dist = dr * dr + dg * dg + db * db;
      if (dist < bestD) { bestD = dist; bestK = k; }
    }
    _depNearBuf[i] = bestK / 31.0;
  }
  return true;
}

// Per-pixel Depth Fog layer: near (0..35% depth) = 100% transparent original game frame;
// deeper/farther (35%..100%) = smoothstep curve ramping to solid pure midnight-navy (#071022).
function _drawDepthFogLayer(ctx, bw, bh) {
  const fogImg = _depFogCtx.createImageData(_SEG_W, _SEG_H);
  const fData = fogImg.data;
  const total = _SEG_W * _SEG_H;
  const miniX = Math.floor(_SEG_W * 0.24);
  const miniY = Math.floor(_SEG_H * 0.68);
  const KNEE = 0.35; // Near 0..35% stays 100% transparent original video
  for (let i = 0; i < total; i++) {
    const y = (i / _SEG_W) | 0;
    const x = i - y * _SEG_W;
    if (x < miniX && y >= miniY) continue; // Keep minimap 100% crisp
    const farness = 1.0 - _depNearBuf[i];  // 0.0 = near, 1.0 = deepest/far
    if (farness <= KNEE) continue;
    const u = Math.min(1.0, (farness - KNEE) / (1.0 - KNEE));
    const smooth = u * u * (3.0 - 2.0 * u); // Smoothstep S-curve
    const a = Math.min(250, Math.round(Math.pow(smooth, 0.85) * 250));
    const p = i << 2;
    fData[p] = 7;       // Pure deep midnight navy (#071022)
    fData[p + 1] = 16;
    fData[p + 2] = 34;
    fData[p + 3] = a;
  }
  _depFogCtx.putImageData(fogImg, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(_depFogCv, 0, 0, bw, bh);
  ctx.restore();
}

// Borderless high-contrast semantic pixel color layers + Chinese object name pills (zero outlines!)
function _drawPixelShapeLayers(ctx, d, bw, bh, hasDepth) {
  const s1State = String(d.s1State || '');
  const dets = Array.isArray(d.detections) ? d.detections : [];
  const matchedDetIdx = new Set();
  const labelsToDraw = [];
  const wantSemBg = !!v3OverlayLayers.sem;
  const wantObjLabels = !!v3OverlayLayers.nav;

  const maskImg = _segMaskCtx.createImageData(_SEG_W, _SEG_H);
  const mData = maskImg.data;
  let hasMaskPixels = false;

  // 1. Classify 128x72 SemSeg pixels into vivid, borderless color layers
  if (ovSemBmp) {
    _segReadCtx.drawImage(ovSemBmp, 0, 0, _SEG_W, _SEG_H);
    const sPx = _segReadCtx.getImageData(0, 0, _SEG_W, _SEG_H).data;
    const total = _SEG_W * _SEG_H;
    const miniX = Math.floor(_SEG_W * 0.24);
    const miniY = Math.floor(_SEG_H * 0.68);

    for (let i = 0; i < total; i++) {
      const y = (i / _SEG_W) | 0;
      const x = i - y * _SEG_W;
      if (x < miniX && y >= miniY) { _segClsBuf[i] = 0; continue; }
      const p = i << 2;
      const r = sPx[p], g = sPx[p + 1], b = sPx[p + 2];
      let bestC = 0, bestD = 1e9;
      for (let c = 0; c < 8; c++) {
        const dr = r - _SEM_LUT[c][0];
        const dg = g - _SEM_LUT[c][1];
        const db = b - _SEM_LUT[c][2];
        const dist = dr * dr + dg * dg + db * db;
        if (dist < bestD) { bestD = dist; bestC = c; }
      }
      _segClsBuf[i] = bestC;
    }

    // 4-connected BFS for foreground semantic objects (3=Vehicle, 7=Person, 6=Water)
    _segCompBuf.fill(-1);
    const comps = [];
    for (let i = 0; i < total; i++) {
      const cls = _segClsBuf[i];
      if ((cls !== 3 && cls !== 7 && cls !== 6) || _segCompBuf[i] !== -1) continue;
      const cid = comps.length;
      let qHead = 0, qTail = 0;
      _segQueue[qTail++] = i;
      _segCompBuf[i] = cid;
      let area = 0, sumX = 0, sumY = 0;
      let minX = _SEG_W, maxX = 0, minY = _SEG_H, maxY = 0;
      let topXSum = 0, topXCnt = 0;
      while (qHead < qTail) {
        const cur = _segQueue[qHead++];
        const cy = (cur / _SEG_W) | 0;
        const cx = cur - cy * _SEG_W;
        area++;
        sumX += cx; sumY += cy;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) { minY = cy; topXSum = cx; topXCnt = 1; }
        else if (cy <= minY + 2) { topXSum += cx; topXCnt++; }
        if (cy > maxY) maxY = cy;
        if (cx > 0 && _segCompBuf[cur - 1] === -1 && _segClsBuf[cur - 1] === cls) { _segCompBuf[cur - 1] = cid; _segQueue[qTail++] = cur - 1; }
        if (cx + 1 < _SEG_W && _segCompBuf[cur + 1] === -1 && _segClsBuf[cur + 1] === cls) { _segCompBuf[cur + 1] = cid; _segQueue[qTail++] = cur + 1; }
        if (cy > 0 && _segCompBuf[cur - _SEG_W] === -1 && _segClsBuf[cur - _SEG_W] === cls) { _segCompBuf[cur - _SEG_W] = cid; _segQueue[qTail++] = cur - _SEG_W; }
        if (cy + 1 < _SEG_H && _segCompBuf[cur + _SEG_W] === -1 && _segClsBuf[cur + _SEG_W] === cls) { _segCompBuf[cur + _SEG_W] = cid; _segQueue[qTail++] = cur + _SEG_W; }
      }
      const minArea = (cls === 6) ? 55 : 14;
      comps.push({
        cid, cls, area, keep: area >= minArea,
        cxNorm: (sumX / Math.max(1, area)) / _SEG_W,
        cyNorm: (sumY / Math.max(1, area)) / _SEG_H,
        wNorm: (maxX - minX + 1) / _SEG_W,
        hNorm: (maxY - minY + 1) / _SEG_H,
        topXNorm: (topXSum / Math.max(1, topXCnt)) / _SEG_W,
        minYNorm: minY / _SEG_H,
        isEgo: false, label: '', fillRgba: [14, 165, 233, 150], badgeHex: '#0ea5e9'
      });
    }

    const kept = comps.filter(c => c.keep).sort((a, b) => b.area - a.area).slice(0, 10);
    // Only tag the SINGLE closest-to-center protagonist/ego-car component so nearby NPCs keep their true label!
    let bestEgoCid = -1, bestEgoDist = 1e9;
    kept.forEach(c => {
      if (s1State !== 'in_vehicle' && c.cls === 7
          && c.cxNorm >= 0.30 && c.cxNorm <= 0.68 && c.cyNorm >= 0.42 && c.cyNorm <= 0.92 && c.hNorm >= 0.16) {
        const dd = Math.hypot(c.cxNorm - 0.48, c.cyNorm - 0.65);
        if (dd < bestEgoDist) { bestEgoDist = dd; bestEgoCid = c.cid; }
      } else if (s1State === 'in_vehicle' && c.cls === 3
          && c.cxNorm >= 0.30 && c.cxNorm <= 0.70 && c.cyNorm >= 0.56 && (c.wNorm * c.hNorm) >= 0.06) {
        const dd = Math.hypot(c.cxNorm - 0.50, c.cyNorm - 0.76);
        if (dd < bestEgoDist) { bestEgoDist = dd; bestEgoCid = c.cid; }
      }
    });
    const keptMap = new Map();
    kept.forEach(c => {
      let bestDet = null, bestDist = 0.24, bestIdx = -1;
      dets.forEach((det, idx) => {
        if (matchedDetIdx.has(idx)) return;
        const info = _DET_ZH[String(det.label || '').toLowerCase()];
        if (!info || info.semCls !== c.cls) return;
        const dist = Math.hypot(Number(det.cx || 0.5) - c.cxNorm, Number(det.cy || 0.5) - c.cyNorm);
        if (dist < bestDist) { bestDist = dist; bestDet = det; bestIdx = idx; }
      });
      if (bestIdx >= 0) matchedDetIdx.add(bestIdx);

      const isEgoProtag = (s1State !== 'in_vehicle') && c.cls === 7 && (c.cid === bestEgoCid || (bestEgoCid < 0 && bestDet && _isDetEgo(bestDet, s1State)));
      const isEgoCar = (s1State === 'in_vehicle') && c.cls === 3 && (c.cid === bestEgoCid || (bestEgoCid < 0 && bestDet && _isDetEgo(bestDet, s1State)));
      c.isEgo = isEgoProtag || isEgoCar;

      const confTxt = bestDet ? ` ${Math.round((bestDet.conf || 0) * 100)}%` : '';
      if (isEgoProtag) {
        c.label = '👤 主角 (已排除)';
        c.fillRgba = [0, 0, 0, 0]; // Keep protagonist 100% crisp original video!
        c.badgeHex = '#94a3b8';
      } else if (isEgoCar) {
        c.label = '🚗 自車 (自身)';
        c.fillRgba = [0, 0, 0, 0]; // Keep ego car 100% crisp original video!
        c.badgeHex = '#2dd4bf';
      } else if (c.cls === 3) {
        c.label = `🚗 車輛${confTxt}`;
        c.fillRgba = _SEM_VIVID_FILL[3];
        c.badgeHex = '#0ea5e9';
      } else if (c.cls === 7) {
        c.label = `🚶 行人${confTxt}`;
        c.fillRgba = _SEM_VIVID_FILL[7];
        c.badgeHex = '#f43f5e';
      } else if (c.cls === 6) {
        c.label = '💧 水域';
        c.fillRgba = _SEM_VIVID_FILL[6];
        c.badgeHex = '#06b6d4';
      }
      keptMap.set(c.cid, c);
      if (wantObjLabels) {
        labelsToDraw.push({
          x: c.topXNorm * bw,
          y: Math.max(48, c.minYNorm * bh - 6),
          text: c.label,
          color: c.badgeHex,
          isEgo: c.isEgo
        });
      }
    });

    // Paint clean, borderless vivid pixel fills (ZERO outline/border strokes!)
    for (let i = 0; i < total; i++) {
      const cls = _segClsBuf[i];
      const cid = _segCompBuf[i];
      let fill = null;
      if (cid >= 0) {
        const comp = keptMap.get(cid);
        if (comp && comp.fillRgba[3] > 0 && (wantSemBg || wantObjLabels)) {
          fill = comp.fillRgba;
        }
      } else if (wantSemBg && (cls === 2 || cls === 5)) {
        // Distinct road (vivid purple) & vegetation (vivid green) layers when SemSeg toggle is ON
        fill = _SEM_VIVID_FILL[cls];
      }
      if (!fill) continue;
      const p = i << 2;
      mData[p] = fill[0];
      mData[p + 1] = fill[1];
      mData[p + 2] = fill[2];
      mData[p + 3] = fill[3];
      hasMaskPixels = true;
    }
  }

  // 2. Unmatched CenterNet detections (door/prop/obstacle/target): borderless foreground pixel fill from Depth + label
  if (wantObjLabels) {
    dets.forEach((det, idx) => {
      if (matchedDetIdx.has(idx)) return;
      const isEgo = _isDetEgo(det, s1State);
      const lblKey = String(det.label || 'prop').toLowerCase();
      const meta = _DET_ZH[lblKey] || { name: `📦 ${lblKey}`, rgb: [250, 204, 21], hex: '#facc15' };
      const text = isEgo
        ? (s1State === 'in_vehicle' ? '🚗 自車 (自身)' : '👤 主角 (已排除)')
        : `${meta.name} ${Math.round((det.conf || 0) * 100)}%`;

      const cxN = Number(det.cx || 0.5), cyN = Number(det.cy || 0.5);
      const wN = Math.max(0.04, Number(det.w || 0.08)), hN = Math.max(0.05, Number(det.h || 0.08));

      // Ego protagonist/car stays 100% original crisp video (no color wash!)
      if (!isEgo && hasDepth) {
        const x0 = Math.max(0, Math.floor((cxN - wN * 0.5) * _SEG_W));
        const x1 = Math.min(_SEG_W - 1, Math.ceil((cxN + wN * 0.5) * _SEG_W));
        const y0 = Math.max(0, Math.floor((cyN - hN * 0.5) * _SEG_H));
        const y1 = Math.min(_SEG_H - 1, Math.ceil((cyN + hN * 0.5) * _SEG_H));
        const rx = Math.max(1, (x1 - x0) * 0.5), ry = Math.max(1, (y1 - y0) * 0.5);
        const midX = (x0 + x1) * 0.5, midY = (y0 + y1) * 0.5;
        const vals = [];
        for (let y = y0; y <= y1; y++) {
          for (let x = x0; x <= x1; x++) {
            const dx = (x - midX) / rx, dy = (y - midY) / ry;
            if (dx * dx + dy * dy > 1.15) continue;
            vals.push(_depNearBuf[y * _SEG_W + x]);
          }
        }
        vals.sort((a, b) => a - b);
        const thr = vals.length ? vals[Math.floor(vals.length * 0.45)] : 0.3;
        for (let y = y0; y <= y1; y++) {
          for (let x = x0; x <= x1; x++) {
            const dx = (x - midX) / rx, dy = (y - midY) / ry;
            if (dx * dx + dy * dy > 1.10) continue;
            const ii = y * _SEG_W + x;
            if (_depNearBuf[ii] < thr) continue;
            const p = ii << 2;
            if (mData[p + 3] < 120) {
              mData[p] = meta.rgb[0];
              mData[p + 1] = meta.rgb[1];
              mData[p + 2] = meta.rgb[2];
              mData[p + 3] = 150;
              hasMaskPixels = true;
            }
          }
        }
      }
      labelsToDraw.push({
        x: cxN * bw,
        y: Math.max(48, (cyN - hN * 0.5) * bh - 6),
        text, color: isEgo ? '#94a3b8' : meta.hex, isEgo
      });
    });
  }

  // Composite borderless vivid color regions smoothly onto live video
  if (hasMaskPixels) {
    _segMaskCtx.putImageData(maskImg, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(_segMaskCv, 0, 0, bw, bh);
    ctx.restore();
  }

  // Draw crisp object-name pill labels (no outlines around objects!)
  if (labelsToDraw.length) {
    ctx.save();
    ctx.font = 'bold 11px -apple-system,BlinkMacSystemFont,ui-monospace,sans-serif';
    ctx.textAlign = 'center';
    labelsToDraw.forEach(lb => {
      const padX = 8;
      const tw = ctx.measureText(lb.text).width + padX * 2;
      const bx = Math.max(6, Math.min(bw - tw - 6, lb.x - tw * 0.5));
      const by = Math.max(46, Math.min(bh - 52, lb.y - 16));
      ctx.fillStyle = lb.isEgo ? 'rgba(15,23,42,0.68)' : 'rgba(7,12,23,0.84)';
      ctx.beginPath();
      ctx.roundRect(bx, by, tw, 19, 9.5);
      ctx.fill();
      ctx.fillStyle = lb.color;
      ctx.beginPath();
      ctx.arc(bx + 7, by + 9.5, 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = lb.isEgo ? '#cbd5e1' : '#f8fafc';
      ctx.textAlign = 'left';
      ctx.fillText(lb.text, bx + 13, by + 13);
    });
    ctx.restore();
  }
}

// Continuous screen-ground facing tracker for 3rd-person protagonist:
// (0, -1) = facing away from camera (normal forward), (0, +1) = facing TOWARD camera (left/right mirrored!)
const _egoFacing = { fx: 0.0, fy: -1.0, lastMs: 0 };

function _normStickVal(v) {
  const n = Number(v || 0);
  if (!Number.isFinite(n)) return 0;
  return Math.max(-1, Math.min(1, Math.abs(n) > 1.5 ? n / 32767.0 : n));
}

function _updateEgoFacing(d) {
  const now = performance.now();
  const dt = _egoFacing.lastMs ? Math.max(0.01, Math.min(0.25, (now - _egoFacing.lastMs) / 1000.0)) : 0.05;
  _egoFacing.lastMs = now;

  const s1State = String(d.s1State || '');
  const ac = d.actCont || d.rawAct || {};
  const lx = _normStickVal(ac.lx);
  const ly = _normStickVal(ac.ly);
  const rx = _normStickVal(ac.rx);
  const mn = d.minimapNav || {};

  // Prefer ground-truth 360° player arrow heading from bottom-left minimap when detected!
  if (mn.arrowDetected && Number.isFinite(Number(mn.arrowHeadingDeg))) {
    const rad = Number(mn.arrowHeadingDeg) * Math.PI / 180.0;
    const tx = Math.sin(rad);
    const ty = -Math.cos(rad); // 0° = UP (away from camera), ±180° = DOWN (facing camera!)
    const a = Math.min(0.65, dt * 10.0);
    _egoFacing.fx += (tx - _egoFacing.fx) * a;
    _egoFacing.fy += (ty - _egoFacing.fy) * a;
  } else if (s1State === 'in_vehicle') {
    // Chase camera sits behind the vehicle -> facing away from camera (0, -1)
    const a = Math.min(0.35, dt * 5.0);
    _egoFacing.fx += (0 - _egoFacing.fx) * a;
    _egoFacing.fy += (-1 - _egoFacing.fy) * a;
  } else {
    const mag = Math.hypot(lx, ly);
    if (mag >= 0.14) {
      // In GTA 3rd-person on-foot, pushing left stick rotates protagonist to face (lx, ly) in camera-ground space
      // ly < 0 = away from camera, ly > 0 = toward camera!
      const tx = lx / mag;
      const ty = ly / mag;
      const a = Math.min(0.45, dt * 6.5);
      _egoFacing.fx += (tx - _egoFacing.fx) * a;
      _egoFacing.fy += (ty - _egoFacing.fy) * a;
    } else if (Math.abs(rx) >= 0.12) {
      // Orbiting camera around stationary protagonist rotates facing vector counter to camera yaw
      const dAng = -rx * dt * 2.1;
      const ca = Math.cos(dAng), sa = Math.sin(dAng);
      const nfx = _egoFacing.fx * ca - _egoFacing.fy * sa;
      const nfy = _egoFacing.fx * sa + _egoFacing.fy * ca;
      _egoFacing.fx = nfx;
      _egoFacing.fy = nfy;
    }
  }
  const norm = Math.hypot(_egoFacing.fx, _egoFacing.fy);
  if (norm > 1e-4) { _egoFacing.fx /= norm; _egoFacing.fy /= norm; }
  else { _egoFacing.fx = 0; _egoFacing.fy = -1; }

  const facingCamera = (s1State !== 'in_vehicle') && (_egoFacing.fy > 0.22);
  const facingSide = (s1State !== 'in_vehicle') && !facingCamera && (Math.abs(_egoFacing.fx) > 0.62);
  return {
    fx: _egoFacing.fx,
    fy: _egoFacing.fy,
    lx, ly, rx,
    facingCamera,
    facingSide,
    mirrorSign: facingCamera ? -1 : 1,
    badgeZh: facingCamera
      ? '👤 面向鏡頭(鏡像)'
      : (facingSide ? (_egoFacing.fx < 0 ? '👤 側向左' : '👤 側向右') : '')
  };
}

function drawV3VideoOverlay(d) {
  if (!v3OverlayOn || !cFsdHud || !d || videoHidden || !lite.connected) return;
  const vbox = document.getElementById('vbox');
  const bw = vbox ? vbox.clientWidth : 960;
  const bh = vbox ? vbox.clientHeight : 540;
  if (bw < 60 || bh < 60) return;
  const dpr = Math.min(1.5, window.devicePixelRatio || 1);
  const tw = Math.round(bw * dpr), th = Math.round(bh * dpr);
  if (cFsdHud.width !== tw || cFsdHud.height !== th) {
    cFsdHud.width = tw; cFsdHud.height = th;
  }
  const ctx = cFsdHud.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, bw, bh);

  // 1. Per-pixel Depth Fog Layer (near = 100% original video, deeper/farther = smoothstep solid #071022)
  const hasDepth = (v3OverlayLayers.depth || v3OverlayLayers.nav) ? _decodeDepthNearness() : false;
  if (v3OverlayLayers.depth && hasDepth) {
    _drawDepthFogLayer(ctx, bw, bh);
  }

  // 2. Borderless Vivid Semantic Color Layers + Object Name Labels (protagonist/ego untouched!)
  if (v3OverlayLayers.sem || v3OverlayLayers.nav) {
    _drawPixelShapeLayers(ctx, d, bw, bh, hasDepth);
  }

  // 3. Facing-Aware Bearing / Compass / Perspective Sightline Corridor & Triangle
  if (v3OverlayLayers.nav) {
    const cx = bw * 0.5;
    const lcr = d.depthClearanceLCR || [0.85, 0.85, 0.85];
    const rcx = Math.max(-1, Math.min(1, Number(d.roadCenterX || 0)));
    const navSteer = Math.max(-1, Math.min(1, Number(d.navSteerAux || 0)));
    const hasGps = !!d.hasGpsAux || !!(d.minimapNav && d.minimapNav.gpsRouteDetected);
    const mn = d.minimapNav || {};
    const effNavSteer = (mn.gpsRouteDetected && Number.isFinite(Number(mn.correctedNavSteer)))
      ? Number(mn.correctedNavSteer) : navSteer;
    const face = _updateEgoFacing(d);
    const s1St = String(d.s1State || '');

    // 3a. Top-Center Fused Heading & Compass Bearing Bar (+ Minimap Arrow + Corrected GPS + Depth LCR)
    const compW = Math.min(480, bw * 0.62);
    const compY = 12;
    ctx.fillStyle = 'rgba(7,12,23,0.74)';
    ctx.strokeStyle = face.facingCamera ? 'rgba(250,204,21,0.75)' : (mn.depthGpsConflict ? 'rgba(239,68,68,0.75)' : 'rgba(56,189,248,0.45)');
    ctx.lineWidth = (face.facingCamera || mn.depthGpsConflict) ? 1.4 : 1;
    ctx.beginPath();
    ctx.roundRect(cx - compW / 2, compY, compW, 28, 7);
    ctx.fill(); ctx.stroke();

    // Bearing ticks + center reference
    ctx.strokeStyle = 'rgba(148,163,184,0.45)';
    for (let t = -4; t <= 4; t++) {
      const tx = cx + (t / 4) * (compW * 0.30);
      const thh = (t === 0) ? 10 : 5;
      ctx.beginPath(); ctx.moveTo(tx, compY + 26 - thh); ctx.lineTo(tx, compY + 26); ctx.stroke();
    }
    // Road center marker (purple diamond)
    if (d.hasRoad) {
      const rx = cx + rcx * (compW * 0.30);
      ctx.fillStyle = '#c084fc';
      ctx.beginPath();
      ctx.moveTo(rx, compY + 4); ctx.lineTo(rx + 5, compY + 11); ctx.lineTo(rx, compY + 18); ctx.lineTo(rx - 5, compY + 11);
      ctx.closePath(); ctx.fill();
    }
    // Bearing chevron (mirrored when protagonist faces camera!)
    const rawTargetSteer = hasGps ? effNavSteer : rcx;
    const dispTargetSteer = rawTargetSteer * face.mirrorSign;
    const targetX = cx + Math.max(-1, Math.min(1, dispTargetSteer)) * (compW * 0.30);
    ctx.fillStyle = face.facingCamera ? '#facc15' : (hasGps ? '#4ade80' : '#22d3ee');
    ctx.beginPath();
    ctx.moveTo(targetX, compY + 24);
    ctx.lineTo(targetX - 6, compY + 13);
    ctx.lineTo(targetX + 6, compY + 13);
    ctx.closePath(); ctx.fill();
    ctx.font = 'bold 10px ui-monospace,monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = face.facingCamera ? '#fde047' : '#e2e8f0';
    const arrPart = mn.arrowDetected
      ? `🧭箭頭${Number(mn.arrowHeadingDeg) >= 0 ? '+' : ''}${Math.round(Number(mn.arrowHeadingDeg))}°${face.facingCamera ? '(鏡)' : ''}`
      : (face.badgeZh || '🧭--');
    const gpsPart = mn.gpsRouteDetected
      ? ` 🗺️修${Number(mn.correctedTurnDeg) >= 0 ? '+' : ''}${Math.round(Number(mn.correctedTurnDeg))}°`
      : (hasGps ? ` GPS${effNavSteer >= 0 ? '+' : ''}${effNavSteer.toFixed(2)}` : ` 路心${rcx >= 0 ? '+' : ''}${rcx.toFixed(2)}`);
    ctx.fillText(arrPart + gpsPart, cx - compW / 2 + 8, compY + 17);
    ctx.textAlign = 'right';
    ctx.fillStyle = mn.depthGpsConflict ? '#f87171' : '#7dd3fc';
    ctx.fillText(`L${Math.round(lcr[0]*100)} C${Math.round(lcr[1]*100)} R${Math.round(lcr[2]*100)}%`, cx + compW / 2 - 8, compY + 17);

    // 3b. Facing-Aware Classic Perspective Sightline Corridor (twin rails + sightline triangle)
    const minClr = Math.min(Number(lcr[0] ?? 0.85), Number(lcr[1] ?? 0.85), Number(lcr[2] ?? 0.85));
    const centerClr = Number(lcr[1] ?? 0.85);
    const riskVal = Number(d.riskProbCal || 0);
    const traj = Array.isArray(d.traj5) ? d.traj5 : [];
    const trajAim = traj.length ? Math.max(-0.85, Math.min(0.85, Number((traj[traj.length - 1] || [])[0] || 0))) : 0;
    const egoIntendedSteer = hasGps ? effNavSteer : (d.hasRoad ? rcx * 0.80 : trajAim * 0.70);

    // Anchor at protagonist's feet when on-foot (if ego detection present)
    const egoDet = (s1St !== 'in_vehicle' && Array.isArray(d.detections))
      ? d.detections.find(det => _isDetEgo(det, s1St))
      : null;
    const anchorX = egoDet ? Math.max(bw * 0.28, Math.min(bw * 0.72, Number(egoDet.cx || 0.5) * bw)) : cx;
    const anchorY = egoDet ? Math.max(bh * 0.62, Math.min(bh * 0.94, (Number(egoDet.cy || 0.65) + Number(egoDet.h || 0.35) * 0.42) * bh)) : (bh * 0.95);

    const isRed = riskVal > 0.60 || centerClr < 0.25 || !!d.safetyBrakeActive;
    const isOrg = !isRed && (riskVal > 0.35 || centerClr < 0.45 || minClr < 0.28);
    const railRgb = isRed ? '239,68,68' : (isOrg ? '249,115,22' : '34,225,155');
    const railHex = isRed ? '#ef4444' : (isOrg ? '#f97316' : '#22e19b');

    const steps = 10;
    const leftPts = [], rightPts = [], midPts = [];
    let gradY0 = bh * 0.56, gradY1 = bh * 0.96;

    if (face.facingCamera) {
      // Protagonist facing TOWARD camera:
      // Ego-left (-steer) mirrors to SCREEN RIGHT (+x), ego-right (+steer) mirrors to SCREEN LEFT (-x)!
      // Corridor projects outward from protagonist's feet toward foreground, widening in 3D perspective.
      const stickActive = Math.hypot(face.lx, face.ly) >= 0.14;
      const mirroredEgoSteer = -egoIntendedSteer; // Character wants LEFT -> mask sweeps RIGHT!
      const screenBias = Math.max(-0.92, Math.min(0.92,
        stickActive ? (face.lx * 0.55 + mirroredEgoSteer * 0.45) : (mirroredEgoSteer * 0.85 + face.fx * 0.35)
      ));
      const yStart = Math.max(bh * 0.60, Math.min(bh * 0.76, anchorY - bh * 0.08));
      const yEnd = bh * 0.97;
      const halfNearBody = bw * 0.055;
      const halfCamFront = bw * 0.21;
      gradY0 = yStart; gradY1 = yEnd;

      for (let i = 0; i <= steps; i++) {
        const t = i / steps; // 0 = at protagonist, 1 = extending outward toward camera
        const y = yStart + (yEnd - yStart) * t;
        const halfW = halfNearBody * (1 - t) + halfCamFront * Math.pow(t, 0.92);
        const curveX = anchorX + screenBias * bw * 0.26 * (t * t);
        midPts.push({ x: curveX, y });
        leftPts.push({ x: curveX - halfW, y });
        rightPts.push({ x: curveX + halfW, y });
      }
    } else if (face.facingSide) {
      // Protagonist facing sideways (left or right across screen): sweep corridor smoothly laterally
      const sideSign = face.fx >= 0 ? 1 : -1;
      const xStart = anchorX;
      const xEnd = Math.max(bw * 0.10, Math.min(bw * 0.90, anchorX + sideSign * bw * 0.30));
      const yStart = Math.min(bh * 0.92, anchorY);
      const yEnd = Math.max(bh * 0.58, yStart - bh * 0.16 + face.fy * bh * 0.10);
      gradY0 = Math.min(yStart, yEnd); gradY1 = Math.max(yStart, yEnd);

      for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const mx = xStart + (xEnd - xStart) * t;
        const my = yStart + (yEnd - yStart) * t;
        const halfH = bh * (0.095 * (1 - t) + 0.032 * t);
        midPts.push({ x: mx, y: my });
        leftPts.push({ x: mx, y: my - halfH });
        rightPts.push({ x: mx, y: my + halfH });
      }
    } else {
      // Normal forward view (facing away from camera): classic converging rails into horizon
      const aimBias = Math.max(-0.85, Math.min(0.85, egoIntendedSteer + face.fx * 0.25));
      const yBot = bh * 0.96;
      const yTop = bh * 0.56;
      const halfBot = bw * 0.23;
      const halfTop = bw * 0.048;
      gradY0 = yTop; gradY1 = yBot;

      for (let i = 0; i <= steps; i++) {
        const t = i / steps; // 0 = bottom (near), 1 = horizon (far)
        const y = yBot + (yTop - yBot) * t;
        const halfW = halfBot * Math.pow(1 - t, 1.15) + halfTop * t;
        const curveX = cx + aimBias * bw * 0.24 * (t * t);
        midPts.push({ x: curveX, y });
        leftPts.push({ x: curveX - halfW, y });
        rightPts.push({ x: curveX + halfW, y });
      }
    }

    // Translucent perspective corridor ribbon
    ctx.beginPath();
    ctx.moveTo(leftPts[0].x, leftPts[0].y);
    for (let i = 1; i <= steps; i++) ctx.lineTo(leftPts[i].x, leftPts[i].y);
    for (let i = steps; i >= 0; i--) ctx.lineTo(rightPts[i].x, rightPts[i].y);
    ctx.closePath();
    const corrGrad = ctx.createLinearGradient(0, gradY0, 0, gradY1);
    corrGrad.addColorStop(0, `rgba(${railRgb},0.06)`);
    corrGrad.addColorStop(0.55, `rgba(${railRgb},0.15)`);
    corrGrad.addColorStop(1, `rgba(${railRgb},0.26)`);
    ctx.fillStyle = corrGrad;
    ctx.fill();

    // Subtle perspective depth rungs
    ctx.strokeStyle = 'rgba(255,255,255,0.14)';
    ctx.lineWidth = 1;
    for (let i = 2; i < steps; i += 2) {
      ctx.beginPath();
      ctx.moveTo(leftPts[i].x, leftPts[i].y);
      ctx.lineTo(rightPts[i].x, rightPts[i].y);
      ctx.stroke();
    }

    // Twin converging perspective rails (left + right)
    const drawRail = (pts) => {
      ctx.beginPath();
      ctx.moveTo(pts[0].x, pts[0].y);
      for (let i = 1; i <= steps; i++) ctx.lineTo(pts[i].x, pts[i].y);
      ctx.strokeStyle = `rgba(${railRgb},0.35)`;
      ctx.lineWidth = 6.5;
      ctx.lineCap = 'round';
      ctx.stroke();
      ctx.strokeStyle = railHex;
      ctx.lineWidth = 2.4;
      ctx.stroke();
    };
    drawRail(leftPts);
    drawRail(rightPts);

    // Center dashed sightline axis
    ctx.save();
    ctx.setLineDash([6, 6]);
    ctx.beginPath();
    ctx.moveTo(midPts[0].x, midPts[0].y);
    for (let i = 1; i <= steps; i++) ctx.lineTo(midPts[i].x, midPts[i].y);
    ctx.strokeStyle = 'rgba(255,255,255,0.42)';
    ctx.lineWidth = 1.4;
    ctx.stroke();
    ctx.restore();

    // Forward Sightline Extension Triangle pointing in protagonist's true heading!
    const pTip = midPts[steps];
    const pPrev = midPts[steps - 2];
    const ang = Math.atan2(pTip.y - pPrev.y, pTip.x - pPrev.x);
    const triLen = 18;
    const triHalf = 11;
    const tipX = pTip.x + Math.cos(ang) * triLen;
    const tipY = pTip.y + Math.sin(ang) * triLen;
    const baseLX = pTip.x + Math.cos(ang + Math.PI * 0.5) * triHalf;
    const baseLY = pTip.y + Math.sin(ang + Math.PI * 0.5) * triHalf;
    const baseRX = pTip.x + Math.cos(ang - Math.PI * 0.5) * triHalf;
    const baseRY = pTip.y + Math.sin(ang - Math.PI * 0.5) * triHalf;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(tipX, tipY);
    ctx.lineTo(baseLX, baseLY);
    ctx.lineTo(baseRX, baseRY);
    ctx.closePath();
    ctx.fillStyle = (face.facingCamera || hasGps) ? 'rgba(250,204,21,0.90)' : `rgba(${railRgb},0.85)`;
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();

    // 3c. Bottom-Left Compact V3.3 Telemetry Strip (Calibrated Speed + Friendly Tag)
    const calSpd = webComputeCalibratedSpeed(d);
    const risk = Math.round(Number(d.riskProbCal || 0) * 100);
    const tagZh = webFriendlyTagZh((d.minimalFSM && d.minimalFSM.lastTag) || d.fsmOverride || '');
    const hudTxt = `${d.s1StateZh || '-'} | ${calSpd.badgeZh} | ⚠️ Risk ${risk}% | ${tagZh}`;
    ctx.font = 'bold 11px ui-monospace,monospace';
    const twTxt = ctx.measureText(hudTxt).width + 16;
    ctx.fillStyle = 'rgba(7,12,23,0.72)';
    ctx.strokeStyle = risk > 50 ? '#ef4444' : 'rgba(34,211,238,0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(10, bh - 32, twTxt, 22, 6);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#f8fafc';
    ctx.textAlign = 'left';
    ctx.fillText(hudTxt, 18, bh - 17);
  }
  ctx.restore();
}

function isFsdHudActive() {
  if (fsdHudUserPref !== null) return fsdHudUserPref;
  return !!lite.fsdHudEnabled;
}

function updateFsdButton() {
  const on = isFsdHudActive();
  const isV22 = (lite.enginePreset === 'local-world-model-v2');
  const b = document.getElementById('bFsd');
  if (b) {
    b.textContent = on ? '👁️ 模型預覽 ON' : '👁️ 模型預覽';
    b.className = on ? 'ok' : '';
  }
  const mb = document.getElementById('mBtnPreview');
  if (mb) {
    mb.textContent = lite.aiRunning ? '⚡ AI 推論中' : (on ? '👁️ 模型預覽 ON' : '👁️ 開啟模型預覽');
    mb.className = (lite.aiRunning || on) ? 'ok' : '';
  }
  const bAr = document.getElementById('bAr');
  if (bAr) {
    bAr.style.display = isV22 ? 'none' : '';
    bAr.textContent = videoArOn ? '🎨 畫面疊層 ON' : '🎨 畫面疊層';
    bAr.className = videoArOn ? 'on' : '';
  }
  const showV3Ov = isV22 && v3OverlayOn && !videoHidden && lite.connected;
  const showV1Ov = !isV22 && on && videoArOn && !videoHidden && lite.connected;
  cFsdHud.style.display = (showV3Ov || showV1Ov) ? 'block' : 'none';
  if (!isV22 && on && !videoHidden && !document.hidden && lite.connected) {
    if (!fsdHudTimer) {
      pollFsdHud();
      fsdHudTimer = setInterval(pollFsdHud, 160);
    }
  } else if (fsdHudTimer) {
    clearInterval(fsdHudTimer);
    fsdHudTimer = null;
  }
}

/* Unified Tab 1: V3 All-Model Visualizer */
const V3_SIX_STAGES = [
  { id: 'find_car', shortZh: '找車', aliases: ['find_car', 'scan_surroundings'] },
  { id: 'approach_car', shortZh: '貼近', aliases: ['approach_car'] },
  { id: 'enter_and_hotwire', shortZh: '上車/勾鎖/點火', aliases: ['enter_and_hotwire', 'enter_car', 'hotwire'] },
  { id: 'mark_paynspray_map', shortZh: '設地圖點', aliases: ['mark_paynspray_map'] },
  { id: 'drive_to_paynspray', shortZh: '開車', aliases: ['drive_to_paynspray', 'drive_cruise'] },
  { id: 'sell_car_menu', shortZh: '賣車', aliases: ['sell_car_menu'] }
];
const v3ConfigState = {
  vlmAssistEnabled: true,
  vlmMapAndSellOnly: true,
  intentStageLockEnabled: true,
  eventROIOcrEnabled: true,
  continuousEventROIEnabled: true,
  worldModelEngine: 'auto',
  activeEngine: 'v3',
  v4Available: false,
  v5Available: false,
  fallbackReason: null,
  recording: false
};

function renderV3SixStageBar(d) {
  const grid = document.getElementById('v3Stage6Grid');
  const fill = document.getElementById('v3Stage6Fill');
  const sum = document.getElementById('v3Stage6Summary');
  if (!grid) return;
  const activeId = String(d.activeIntentNode || '').toLowerCase();
  let curIdx = V3_SIX_STAGES.findIndex(st => st.id === activeId || st.aliases.includes(activeId));
  if (curIdx < 0) {
    const rawIdx = Number(d.activeIntentIndex || 0);
    curIdx = Math.max(0, Math.min(V3_SIX_STAGES.length - 1, rawIdx));
  }
  const prog = String(d.intentProgress || '').toLowerCase();
  const doneAll = (curIdx === V3_SIX_STAGES.length - 1) && (prog === 'done' || prog === 'completed');
  const pct = doneAll ? 100 : Math.round(((curIdx + 1) / V3_SIX_STAGES.length) * 100);
  if (fill) fill.style.width = `${pct}%`;
  if (sum) {
    const reg = Number(d.stageRegressionCount || 0);
    sum.textContent = `階段 ${curIdx + 1}/6 (${V3_SIX_STAGES[curIdx].shortZh}) • ${pct}% • 倒退 ${reg} 次`;
  }
  grid.innerHTML = V3_SIX_STAGES.map((st, idx) => {
    const isDone = doneAll || idx < curIdx;
    const isAct = !doneAll && idx === curIdx;
    const cls = isDone ? 'v3-st6 done' : (isAct ? 'v3-st6 active' : 'v3-st6');
    const ico = isDone ? '✓' : (isAct ? '▶' : '○');
    return `<div class="${cls}" title="${esc(st.id)}">
      <div class="v3-st6-idx">${ico} S${idx + 1}</div>
      <div class="v3-st6-name">${esc(st.shortZh)}</div>
    </div>`;
  }).join('');
}

function syncV3ConfigUI(d) {
  if (typeof d.vlmAssistEnabled === 'boolean') v3ConfigState.vlmAssistEnabled = d.vlmAssistEnabled;
  if (typeof d.vlmMapAndSellOnly === 'boolean') v3ConfigState.vlmMapAndSellOnly = d.vlmMapAndSellOnly;
  if (typeof d.intentStageLockEnabled === 'boolean') v3ConfigState.intentStageLockEnabled = d.intentStageLockEnabled;
  if (typeof d.eventROIOcrEnabled === 'boolean') v3ConfigState.eventROIOcrEnabled = d.eventROIOcrEnabled;
  if (typeof d.continuousEventROIEnabled === 'boolean') v3ConfigState.continuousEventROIEnabled = d.continuousEventROIEnabled;
  if (typeof d.worldModelEngine === 'string' && d.worldModelEngine) v3ConfigState.worldModelEngine = d.worldModelEngine;
  else if (typeof d.requestedEngine === 'string' && d.requestedEngine) v3ConfigState.worldModelEngine = d.requestedEngine;
  const bBuild = document.getElementById('pAppBuild');
  if (bBuild && typeof d.appBuildBadge === 'string' && d.appBuildBadge) {
    bBuild.textContent = d.appBuildBadge;
  }
  if (typeof d.activeEngine === 'string' && d.activeEngine) v3ConfigState.activeEngine = d.activeEngine;
  if (typeof d.v4Available === 'boolean') v3ConfigState.v4Available = d.v4Available;
  if (typeof d.v5Available === 'boolean') v3ConfigState.v5Available = d.v5Available;
  if (d.fallbackReason !== undefined) v3ConfigState.fallbackReason = d.fallbackReason || null;
  v3ConfigState.recording = !!d.recording;

  const bAuto = document.getElementById('btnEngAuto');
  const bV3 = document.getElementById('btnEngV3');
  const bV4 = document.getElementById('btnEngV4');
  const bV5 = document.getElementById('btnEngV5');
  if (bAuto) bAuto.className = `v3-ctrl-btn ${v3ConfigState.worldModelEngine === 'auto' ? 'on' : ''}`;
  if (bV3) bV3.className = `v3-ctrl-btn ${v3ConfigState.worldModelEngine === 'v3' ? 'on' : ''}`;
  if (bV4) {
    bV4.className = `v3-ctrl-btn ${v3ConfigState.worldModelEngine === 'v4' ? 'on' : ''}`;
    bV4.textContent = v3ConfigState.v4Available ? 'V4.0' : 'V4.0 (未裝)';
  }
  if (bV5) {
    bV5.style.display = (v3ConfigState.v5Available || v3ConfigState.worldModelEngine === 'v5') ? 'inline-block' : 'none';
    bV5.className = `v3-ctrl-btn ${v3ConfigState.worldModelEngine === 'v5' ? 'on' : ''}`;
    bV5.textContent = v3ConfigState.v5Available ? 'V5 JEPA' : 'V5 (未裝)';
  }
  const fbPill = document.getElementById('mEngineFallbackPill');
  if (fbPill) {
    if (v3ConfigState.fallbackReason) {
      fbPill.style.display = 'inline-block';
      fbPill.textContent = `↩ 自動退回 ${v3ConfigState.activeEngine.toUpperCase()}`;
      fbPill.title = `V4.0 尚未就緒 (${v3ConfigState.fallbackReason})，安全沿用 V3.3`;
    } else {
      fbPill.style.display = 'none';
    }
  }

  const b1 = document.getElementById('btnCfgVlmAssist');
  if (b1) {
    b1.textContent = `🧠 VLM協助: ${v3ConfigState.vlmAssistEnabled ? 'ON' : 'OFF'}`;
    b1.className = `v3-ctrl-btn ${v3ConfigState.vlmAssistEnabled ? 'on' : ''}`;
  }
  const b2 = document.getElementById('btnCfgVlmMapSell');
  if (b2) {
    b2.textContent = `🗺️ 僅地圖/賣車VLM: ${v3ConfigState.vlmMapAndSellOnly ? 'ON' : 'OFF'}`;
    b2.className = `v3-ctrl-btn ${v3ConfigState.vlmMapAndSellOnly ? 'on' : ''}`;
  }
  const b3 = document.getElementById('btnCfgStageLock');
  if (b3) {
    b3.textContent = `🔒 防倒退鎖: ${v3ConfigState.intentStageLockEnabled ? 'ON' : 'OFF'}`;
    b3.className = `v3-ctrl-btn ${v3ConfigState.intentStageLockEnabled ? 'on' : ''}`;
  }
  const bOcr = document.getElementById('btnCfgEventOcr');
  if (bOcr) {
    bOcr.textContent = `👁️ EventROI OCR: ${v3ConfigState.eventROIOcrEnabled ? 'ON' : 'OFF'}`;
    bOcr.className = `v3-ctrl-btn ${v3ConfigState.eventROIOcrEnabled ? 'on' : ''}`;
  }
  const bGpuRoi = document.getElementById('btnCfgContGpuRoi');
  if (bGpuRoi) {
    bGpuRoi.textContent = `⚡ GPU EventROI: ${v3ConfigState.continuousEventROIEnabled ? 'ON' : 'OFF'}`;
    bGpuRoi.className = `v3-ctrl-btn ${v3ConfigState.continuousEventROIEnabled ? 'on' : ''}`;
  }
  const bRec = document.getElementById('btnV3Record');
  if (bRec) {
    const fCntRec = Number(d.recordedFrames || 0);
    bRec.textContent = v3ConfigState.recording ? `⏹ 停止資料收集 (${fCntRec}幀)` : '⏺ 開始資料收集錄影';
    bRec.className = `v3-ctrl-btn ${v3ConfigState.recording ? 'rec-on' : ''}`;
  }
}

async function setV3WorldModelEngine(mode) {
  const norm = String(mode || 'auto').toLowerCase();
  v3ConfigState.worldModelEngine = norm;
  syncV3ConfigUI({ ...lastV22Data, worldModelEngine: norm });
  const msg = document.getElementById('txtV3CfgMsg');
  if (msg) { msg.textContent = `⏳ 切換世界模型至 ${norm.toUpperCase()}...`; msg.style.color = '#7dd3fc'; }
  try {
    const r = await fetch('/api/v3/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ worldModelEngine: norm })
    });
    const j = await r.json().catch(() => ({}));
    if (r.ok && j.ok !== false) {
      syncV3ConfigUI(j);
      if (msg) {
        if (j.fallbackReason) {
          msg.textContent = `⚠️ V4.0 未安裝，已自動退回 ${j.modelVersion || 'V3.3'}`;
          msg.style.color = '#fbbf24';
        } else {
          msg.textContent = `✅ 引擎切換完成: ${j.modelVersion || norm}`;
          msg.style.color = '#86efac';
        }
      }
      pollV22Models();
    } else {
      if (msg) { msg.textContent = `⚠️ 引擎切換失敗: ${j.error || r.status}`; msg.style.color = '#fbbf24'; }
    }
  } catch (e) {
    if (msg) { msg.textContent = `❌ 引擎切換錯誤: ${e}`; msg.style.color = '#f87171'; }
  }
}

// =========================================================================
// Metal GPU ROI Feature Registry Workbench (0% idle traffic when collapsed)
// =========================================================================
const gpuRoiState = {
  img: null,
  roi: [0.35, 0.35, 0.65, 0.65],
  dragging: false,
  startX: 0,
  startY: 0,
  pollTimer: null,
  canvasBound: false,
};

function _clamp01(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(1, n));
}

function _bindGpuRoiCanvasEvents() {
  if (gpuRoiState.canvasBound) return;
  const cv = document.getElementById('gpuRoiCanvas');
  if (!cv) return;
  gpuRoiState.canvasBound = true;
  const ptOf = (ev) => {
    const r = cv.getBoundingClientRect();
    const clientX = ev.touches ? ev.touches[0].clientX : ev.clientX;
    const clientY = ev.touches ? ev.touches[0].clientY : ev.clientY;
    return [_clamp01((clientX - r.left) / Math.max(1, r.width)), _clamp01((clientY - r.top) / Math.max(1, r.height))];
  };
  const onDown = (ev) => {
    ev.preventDefault();
    const [x, y] = ptOf(ev);
    gpuRoiState.dragging = true;
    gpuRoiState.startX = x;
    gpuRoiState.startY = y;
    gpuRoiState.roi = [x, y, Math.min(1, x + 0.02), Math.min(1, y + 0.02)];
    _syncGpuRoiInputsFromState();
    drawGpuRoiCanvas();
  };
  const onMove = (ev) => {
    if (!gpuRoiState.dragging) return;
    ev.preventDefault();
    const [x, y] = ptOf(ev);
    const x0 = Math.min(gpuRoiState.startX, x);
    const y0 = Math.min(gpuRoiState.startY, y);
    const x1 = Math.max(gpuRoiState.startX, x);
    const y1 = Math.max(gpuRoiState.startY, y);
    gpuRoiState.roi = [x0, y0, Math.max(x0 + 0.015, x1), Math.max(y0 + 0.015, y1)];
    _syncGpuRoiInputsFromState();
    drawGpuRoiCanvas();
  };
  const onUp = () => { gpuRoiState.dragging = false; drawGpuRoiCanvas(); };
  cv.addEventListener('mousedown', onDown);
  window.addEventListener('mousemove', onMove);
  window.addEventListener('mouseup', onUp);
  cv.addEventListener('touchstart', onDown, { passive: false });
  window.addEventListener('touchmove', onMove, { passive: false });
  window.addEventListener('touchend', onUp);
}

function _syncGpuRoiInputsFromState() {
  const [x0, y0, x1, y1] = gpuRoiState.roi.map(v => Number(_clamp01(v).toFixed(3)));
  const e0 = document.getElementById('gpuRoiX0');
  const e1 = document.getElementById('gpuRoiY0');
  const e2 = document.getElementById('gpuRoiX1');
  const e3 = document.getElementById('gpuRoiY1');
  if (e0) e0.value = x0.toFixed(3);
  if (e1) e1.value = y0.toFixed(3);
  if (e2) e2.value = x1.toFixed(3);
  if (e3) e3.value = y1.toFixed(3);
  const lbl = document.getElementById('gpuRoiCoordText');
  if (lbl) lbl.textContent = `ROI: [${x0.toFixed(3)}, ${y0.toFixed(3)}, ${x1.toFixed(3)}, ${y1.toFixed(3)}]`;
}

function syncGpuRoiFromInputs() {
  let x0 = _clamp01(document.getElementById('gpuRoiX0')?.value);
  let y0 = _clamp01(document.getElementById('gpuRoiY0')?.value);
  let x1 = _clamp01(document.getElementById('gpuRoiX1')?.value);
  let y1 = _clamp01(document.getElementById('gpuRoiY1')?.value);
  if (x1 <= x0 + 0.01) x1 = Math.min(1, x0 + 0.05);
  if (y1 <= y0 + 0.01) y1 = Math.min(1, y0 + 0.05);
  gpuRoiState.roi = [x0, y0, x1, y1];
  const lbl = document.getElementById('gpuRoiCoordText');
  if (lbl) lbl.textContent = `ROI: [${x0.toFixed(3)}, ${y0.toFixed(3)}, ${x1.toFixed(3)}, ${y1.toFixed(3)}]`;
  drawGpuRoiCanvas();
}

function resetGpuRoiBox() {
  gpuRoiState.roi = [0.35, 0.35, 0.65, 0.65];
  _syncGpuRoiInputsFromState();
  drawGpuRoiCanvas();
}

function drawGpuRoiCanvas() {
  const cv = document.getElementById('gpuRoiCanvas');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (gpuRoiState.img && gpuRoiState.img.complete && gpuRoiState.img.naturalWidth > 0) {
    ctx.drawImage(gpuRoiState.img, 0, 0, cv.width, cv.height);
  } else {
    ctx.fillStyle = '#060d1c';
    ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.fillStyle = '#64748b';
    ctx.font = '12px monospace';
    ctx.fillText('點擊「📸 擷取 PS5 畫面」載入即時影格以框選 ROI', 48, cv.height / 2);
  }
  const [x0, y0, x1, y1] = gpuRoiState.roi;
  const rx = x0 * cv.width, ry = y0 * cv.height;
  const rw = (x1 - x0) * cv.width, rh = (y1 - y0) * cv.height;
  ctx.fillStyle = 'rgba(56, 189, 248, 0.16)';
  ctx.fillRect(rx, ry, rw, rh);
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 2;
  ctx.strokeRect(rx, ry, rw, rh);
  ctx.fillStyle = '#0ea5e9';
  ctx.fillRect(rx, Math.max(0, ry - 15), Math.min(140, Math.max(78, rw)), 15);
  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 10px monospace';
  ctx.fillText(`ROI ${(rw / cv.width * 100).toFixed(0)}%×${(rh / cv.height * 100).toFixed(0)}%`, rx + 4, Math.max(11, ry - 4));
}

function captureGpuRoiFrame() {
  _bindGpuRoiCanvasEvents();
  const status = document.getElementById('gpuFeatStatusMsg');
  if (status) { status.textContent = '⏳ 擷取即時畫面中...'; status.style.color = '#7dd3fc'; }
  const img = new Image();
  img.onload = () => {
    gpuRoiState.img = img;
    drawGpuRoiCanvas();
    if (status) { status.textContent = `✅ 已擷取 (${img.naturalWidth}×${img.naturalHeight})`; status.style.color = '#86efac'; }
  };
  img.onerror = () => {
    if (status) { status.textContent = '⚠️ 畫面尚未串流'; status.style.color = '#fbbf24'; }
  };
  img.src = `/api/frame_hd.jpg?t=${Date.now()}`;
}

function onGpuRoiToggle(isOpen) {
  _bindGpuRoiCanvasEvents();
  if (gpuRoiState.pollTimer) {
    clearInterval(gpuRoiState.pollTimer);
    gpuRoiState.pollTimer = null;
  }
  if (isOpen) {
    if (!gpuRoiState.img) captureGpuRoiFrame();
    else drawGpuRoiCanvas();
    refreshGpuFeatures();
    gpuRoiState.pollTimer = setInterval(() => {
      const det = document.getElementById('gpuRoiWorkbench');
      if (det && det.open) refreshGpuFeatures();
    }, 1200);
  }
}

async function refreshGpuFeatures() {
  const listEl = document.getElementById('gpuFeatList');
  const badge = document.getElementById('gpuRoiMetalBadge');
  try {
    const r = await fetch('/api/v3/gpu/features?eval=1', { cache: 'no-store' });
    const j = await r.json();
    if (badge) {
      if (j.metalGPUActive) {
        badge.textContent = `⚡ Metal GPU 啟用中 (${Number(j.count || 0)} 個特徵)`;
        badge.style.borderColor = '#22c55e';
        badge.style.color = '#86efac';
      } else {
        badge.textContent = `⚠️ CPU 回退 (${Number(j.count || 0)} 個特徵)`;
        badge.style.borderColor = '#f59e0b';
        badge.style.color = '#fde047';
      }
    }
    const feats = Array.isArray(j.features) ? j.features : [];
    if (!listEl) return;
    if (feats.length === 0) {
      listEl.innerHTML = '<div class="mono" style="font-size:10.5px;color:#64748b;padding:6px;">尚未註冊任何 GPU ROI 特徵（零 GPU/CPU 負擔）</div>';
      return;
    }
    listEl.innerHTML = feats.map(f => {
      const sc = Number(f.liveScore || 0);
      const thr = Number(f.threshold || 0.62);
      const pct = Math.max(0, Math.min(100, sc * 100));
      const matched = Boolean(f.matched);
      const barColor = matched ? '#22c55e' : (sc >= thr * 0.75 ? '#facc15' : '#38bdf8');
      const ms = Number(f.computeMs || 0).toFixed(2);
      const snippet = String(f.jsSnippet || `ctx.gpu.matched("${f.id}", ${thr.toFixed(2)})`);
      const escId = String(f.id || '').replace(/'/g, "\\'");
      const escSnip = snippet.replace(/"/g, '&quot;');
      const roiTxt = Array.isArray(f.roi) ? f.roi.map(v => Number(v).toFixed(2)).join(',') : '';
      return `
        <div style="background:#0a1222;border:1px solid ${matched ? '#22c55e' : '#1e293b'};border-radius:7px;padding:6px 8px;">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <span class="mono" style="font-weight:800;font-size:11px;color:${matched ? '#4ade80' : '#e2e8f0'};">${f.id}</span>
            <span style="font-size:10.5px;color:#94a3b8;">${f.label || ''}</span>
            <span class="mono" style="margin-left:auto;font-size:10.5px;font-weight:800;color:${barColor};">${pct.toFixed(1)}% / ${(thr * 100).toFixed(0)}%</span>
            <span class="mono" style="font-size:9.5px;color:#64748b;">${ms}ms</span>
          </div>
          <div style="height:5px;background:#0f172a;border-radius:99px;overflow:hidden;margin:4px 0;">
            <div style="height:100%;width:${pct.toFixed(1)}%;background:${barColor};transition:width 0.18s ease;"></div>
          </div>
          <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;">
            <span class="mono" style="font-size:9.5px;color:#64748b;">ROI:[${roiTxt}]</span>
            <button type="button" class="v3-ctrl-btn" data-snip="${escSnip}" onclick="copyGpuJsRule(this.dataset.snip)" style="margin-left:auto;padding:2px 6px;font-size:9.5px;">📋 複製 JS 規則</button>
            <button type="button" class="v3-ctrl-btn" onclick="deleteGpuFeature('${escId}')" style="padding:2px 6px;font-size:9.5px;border-color:#7f1d1d;color:#fca5a5;">🗑️ 刪除</button>
          </div>
        </div>
      `;
    }).join('');
  } catch (e) {
    if (badge) { badge.textContent = '❌ 無法連線 :8766'; badge.style.color = '#f87171'; }
  }
}

async function registerGpuFeature() {
  const idEl = document.getElementById('gpuFeatId');
  const lblEl = document.getElementById('gpuFeatLabel');
  const thrEl = document.getElementById('gpuFeatThr');
  const msg = document.getElementById('gpuFeatStatusMsg');
  const rawId = (idEl?.value || '').trim() || `roi_${Date.now().toString(36).slice(-4)}`;
  const label = (lblEl?.value || '').trim() || rawId;
  const threshold = Math.max(0.05, Math.min(0.99, Number(thrEl?.value || 0.62)));
  syncGpuRoiFromInputs();
  if (msg) { msg.textContent = '⏳ GPU 特徵擷取中...'; msg.style.color = '#7dd3fc'; }
  try {
    const r = await fetch('/api/v3/gpu/features', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: rawId, label, roi: gpuRoiState.roi, threshold, enabled: true })
    });
    const j = await r.json();
    if (r.ok && j.ok) {
      if (idEl) idEl.value = '';
      if (lblEl) lblEl.value = '';
      if (msg) { msg.textContent = `✅ 已註冊「${j.feature?.id || rawId}」至 Metal GPU`; msg.style.color = '#86efac'; }
      refreshGpuFeatures();
    } else {
      if (msg) { msg.textContent = `⚠️ 註冊失敗: ${j.error || r.status}`; msg.style.color = '#fbbf24'; }
    }
  } catch (e) {
    if (msg) { msg.textContent = `❌ 錯誤: ${e}`; msg.style.color = '#f87171'; }
  }
}

async function deleteGpuFeature(id) {
  const msg = document.getElementById('gpuFeatStatusMsg');
  try {
    const r = await fetch(`/api/v3/gpu/features?id=${encodeURIComponent(id)}`, { method: 'DELETE' });
    const j = await r.json();
    if (r.ok && j.ok) {
      if (msg) { msg.textContent = `🗑️ 已刪除 ${id}`; msg.style.color = '#cbd5e1'; }
      refreshGpuFeatures();
    }
  } catch (e) {
    if (msg) { msg.textContent = `❌ 刪除失敗: ${e}`; msg.style.color = '#f87171'; }
  }
}

function copyGpuJsRule(snippet) {
  const msg = document.getElementById('gpuFeatStatusMsg');
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(snippet).then(() => {
      if (msg) { msg.textContent = `📋 已複製: ${snippet}`; msg.style.color = '#a5f3fc'; }
    });
  } else if (msg) {
    msg.textContent = snippet;
  }
}

async function toggleV3Config(key) {
  const nextVal = !v3ConfigState[key];
  v3ConfigState[key] = nextVal;
  syncV3ConfigUI({ ...lastV22Data, [key]: nextVal });
  const msg = document.getElementById('txtV3CfgMsg');
  try {
    const r = await fetch('/api/v3/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ [key]: nextVal })
    });
    const j = await r.json().catch(() => ({}));
    if (r.ok && j.ok !== false) {
      if (msg) { msg.textContent = `✅ ${key}=${nextVal}`; msg.style.color = '#86efac'; }
      pollV22Models();
    } else {
      if (msg) { msg.textContent = `⚠️ /api/v3/config HTTP ${r.status}`; msg.style.color = '#fbbf24'; }
    }
  } catch (e) {
    if (msg) { msg.textContent = `❌ 設定失敗: ${e}`; msg.style.color = '#f87171'; }
  }
}

async function toggleV3Recording() {
  const ep = v3ConfigState.recording ? '/api/v3/record/stop' : '/api/v3/record/start';
  const msg = document.getElementById('txtV3CfgMsg');
  try {
    const r = await fetch(ep, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
    const j = await r.json().catch(() => ({}));
    if (r.ok && j.ok !== false) {
      v3ConfigState.recording = !!j.recording;
      syncV3ConfigUI({ ...lastV22Data, recording: v3ConfigState.recording, recordedFrames: j.frameCount || 0 });
      if (msg) {
        msg.textContent = v3ConfigState.recording
          ? `⏺ 錄影中: ${j.runDir || 'rollout'}`
          : `⏹ 已儲存 ${j.frameCount || 0} 幀`;
        msg.style.color = v3ConfigState.recording ? '#fca5a5' : '#86efac';
      }
    } else {
      if (msg) { msg.textContent = `⚠️ 錄影控制失敗: ${j.error || r.status}`; msg.style.color = '#fbbf24'; }
    }
  } catch (e) {
    if (msg) { msg.textContent = `❌ 錄影連線錯誤: ${e}`; msg.style.color = '#f87171'; }
  }
}

async function markV3HardExample() {
  const btn = document.getElementById('btnMarkHardEx');
  const st = document.getElementById('txtHardTagStatus');
  const gtS1 = document.getElementById('selHardGtS1')?.value || 'in_vehicle';
  const actBtn = document.getElementById('selHardBtn')?.value || 'circle';
  const noteEl = document.getElementById('inHardNote');
  const note = (noteEl?.value || '').trim();
  const stageId = (lastV22Data && lastV22Data.activeIntentNode) ? String(lastV22Data.activeIntentNode) : 'unknown';
  if (btn) btn.disabled = true;
  if (st) { st.style.display = 'block'; st.style.color = '#7dd3fc'; st.textContent = '⏳ 正在擷取乾淨 /api/frame.jpg 原圖並寫入 labels.jsonl...'; }
  try {
    const r = await fetch('/api/v3/hard_example', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        groundTruthS1: gtS1,
        subLabel: `${stageId}_${gtS1}`,
        button: actBtn,
        note: note || `Web Debug 標記卡點 (${stageId} / S1=${gtS1} / 修正=${actBtn})`,
        stageId,
        sampleWeight: 6.0
      })
    });
    const j = await r.json().catch(() => ({}));
    if (r.ok && j.ok) {
      if (st) {
        st.style.color = '#86efac';
        st.textContent = `✅ 已寫入下輪訓練資料：${j.imagePath} (${j.frameBytes}B) → labels.jsonl${j.guardWarning ? ' ｜ ' + j.guardWarning : ''}`;
      }
      if (noteEl) noteEl.value = '';
    } else {
      if (st) { st.style.color = '#f87171'; st.textContent = `❌ 標記失敗：${j.error || ('HTTP ' + r.status)}`; }
    }
  } catch (e) {
    if (st) { st.style.color = '#f87171'; st.textContent = `❌ 標記連線錯誤：${e}`; }
  } finally {
    if (btn) btn.disabled = false;
  }
}
const S1_ZH_LABELS = [
  '📋 選單', '🗺️ 地圖', '⏳ 載入', '🚗 載具內', '🚶 步行',
  '🌊 水中', '⭐ 通緝', '❤️ 低血量', '🚨 被捕',
  '🎬 過場', '🔫 戰鬥', '🏠 室內', '❓ 未知'
];
const BTN10_LABELS = ['✕', '○', '□', '△', 'R1', 'L1', '▲', '▼', '◀', '▶'];

function clrBarColor(v) {
  if (v < 0.35) return '#ef4444';
  if (v < 0.65) return '#f59e0b';
  return '#22c55e';
}

function setGaugeBar(barId, txtId, val01, color, suffix = '%', isRaw = false) {
  const b = document.getElementById(barId), t = document.getElementById(txtId);
  const clamped = Math.max(0, Math.min(1, Number(val01 || 0)));
  if (b) { b.style.width = `${(clamped * 100).toFixed(1)}%`; if (color) b.style.background = color; }
  if (t) t.textContent = isRaw ? Number(val01 || 0).toFixed(2) : `${Math.round(clamped * 100)}${suffix}`;
}

function drawModelTrajCanvas(d) {
  const cv = document.getElementById('cModelTraj');
  if (!cv || curTab !== 'models') return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const rw = Math.max(220, cv.clientWidth || 300);
  const rh = Math.max(130, cv.clientHeight || 180);
  if (cv.width !== Math.round(rw * dpr) || cv.height !== Math.round(rh * dpr)) {
    cv.width = Math.round(rw * dpr); cv.height = Math.round(rh * dpr);
  }
  const ctx = cv.getContext('2d');
  ctx.save(); ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, rw, rh);
  ctx.fillStyle = '#070c17';
  ctx.fillRect(0, 0, rw, rh);

  const cx = rw * 0.5, egoY = rh * 0.86, maxR = rh * 0.74;
  // Subtle distance arcs
  ctx.strokeStyle = 'rgba(148,163,184,0.16)';
  ctx.lineWidth = 1;
  [0.33, 0.66, 1.0].forEach(f => {
    ctx.beginPath(); ctx.arc(cx, egoY, maxR * f, Math.PI * 1.12, Math.PI * 1.88); ctx.stroke();
  });

  // 3-zone Depth Clearance Fan (Left / Center / Right)
  const lcr = d.depthClearanceLCR || [0.85, 0.85, 0.85];
  const zones = [
    { a0: Math.PI * 1.15, a1: Math.PI * 1.38, v: Number(lcr[0] ?? 0.85) },
    { a0: Math.PI * 1.39, a1: Math.PI * 1.61, v: Number(lcr[1] ?? 0.85) },
    { a0: Math.PI * 1.62, a1: Math.PI * 1.85, v: Number(lcr[2] ?? 0.85) }
  ];
  zones.forEach(z => {
    const r = Math.max(14, maxR * Math.max(0.12, Math.min(1, z.v)));
    ctx.beginPath();
    ctx.moveTo(cx, egoY);
    ctx.arc(cx, egoY, r, z.a0, z.a1);
    ctx.closePath();
    ctx.fillStyle = z.v < 0.35 ? 'rgba(239,68,68,0.26)' : (z.v < 0.65 ? 'rgba(245,158,11,0.22)' : 'rgba(34,197,94,0.18)');
    ctx.fill();
    ctx.strokeStyle = clrBarColor(z.v);
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.arc(cx, egoY, r, z.a0, z.a1); ctx.stroke();
  });

  // Road Center Guide Line
  const rcx = Math.max(-1, Math.min(1, Number(d.roadCenterX || 0)));
  if (d.hasRoad) {
    ctx.strokeStyle = 'rgba(146,82,184,0.85)';
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx, egoY);
    ctx.lineTo(cx + rcx * rw * 0.36, egoY - maxR * 0.92);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // V3 5-Step Predicted Trajectory (Traj5: pt[0] in [-1,1] horiz, pt[1] in [+0.75 bottom -> -0.35 horizon])
  const traj = Array.isArray(d.traj5) ? d.traj5 : [];
  if (traj.length >= 2) {
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.moveTo(cx, egoY);
    const rPts = traj.map((pt, idx) => {
      const u = Array.isArray(pt) ? Number(pt[0] || 0) : 0;
      const v = Array.isArray(pt) ? Number(pt[1] || (0.6 - idx * 0.14)) : (0.6 - idx * 0.14);
      const fwd = Math.max(0.08, Math.min(1.0, (0.78 - v) / 1.12));
      return {
        x: cx + Math.max(-0.9, Math.min(0.9, u)) * rw * 0.42,
        y: egoY - fwd * maxR * 0.90
      };
    });
    rPts.forEach(p => ctx.lineTo(p.x, p.y));
    ctx.stroke();
    rPts.forEach((p, idx) => {
      ctx.fillStyle = idx === rPts.length - 1 ? '#4ade80' : '#67e8f9';
      ctx.beginPath(); ctx.arc(p.x, p.y, idx === rPts.length - 1 ? 4 : 2.8, 0, Math.PI * 2); ctx.fill();
    });
  } else {
    // Steer arrow fallback from rawAct.lx
    const raw = d.rawAct || {};
    const steer = Number(raw.lx || 0);
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(cx, egoY);
    ctx.quadraticCurveTo(cx, egoY - maxR * 0.45, cx + steer * rw * 0.34, egoY - maxR * 0.82);
    ctx.stroke();
  }

  // Detected External Objects (exclude third-person protagonist / chase-cam ego vehicle from radar!)
  const dets = Array.isArray(d.detections) ? d.detections : [];
  const s1St = String(d.s1State || '');
  dets.forEach(det => {
    if (_isDetEgo(det, s1St)) return;
    const meta = _DET_ZH[String(det.label || '').toLowerCase()] || { name: String(det.label || '物'), hex: '#38bdf8' };
    const px = Math.max(14, Math.min(rw - 14, Number(det.cx || 0.5) * rw));
    const py = Math.max(14, Math.min(egoY - 12, Number(det.cy || 0.5) * egoY));
    ctx.fillStyle = meta.hex;
    ctx.beginPath(); ctx.arc(px, py, 5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = '#fde047';
    ctx.font = 'bold 9px ui-monospace,monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`${meta.name} ${Math.round((det.conf || 0) * 100)}%`, px, py - 8);
  });

  // Ego triangle
  ctx.fillStyle = '#22c55e';
  ctx.beginPath();
  ctx.moveTo(cx, egoY - 8); ctx.lineTo(cx - 6, egoY + 5); ctx.lineTo(cx + 6, egoY + 5);
  ctx.closePath(); ctx.fill();
  ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2; ctx.stroke();
  ctx.restore();
}

let lastVitalitySig = '';
let lastV22StatusAt = 0;

function vitalityColorSet(score) {
  if (score >= 70) {
    return {
      hex: '#22c55e',
      glow: 'rgba(34,197,94,0.28)',
      halo: 'rgba(34,197,94,0.32)',
      bg: 'rgba(34,197,94,0.15)',
      border: 'rgba(34,197,94,0.56)',
      cardBorder: 'rgba(34,197,94,0.42)'
    };
  }
  if (score >= 40) {
    return {
      hex: '#f59e0b',
      glow: 'rgba(245,158,11,0.28)',
      halo: 'rgba(245,158,11,0.32)',
      bg: 'rgba(245,158,11,0.16)',
      border: 'rgba(245,158,11,0.58)',
      cardBorder: 'rgba(245,158,11,0.44)'
    };
  }
  return {
    hex: '#ef4444',
    glow: 'rgba(239,68,68,0.32)',
    halo: 'rgba(239,68,68,0.36)',
    bg: 'rgba(239,68,68,0.18)',
    border: 'rgba(239,68,68,0.68)',
    cardBorder: 'rgba(239,68,68,0.56)'
  };
}

function renderLiveVitalitySparkline(d) {
  if (!d) return;
  const score = Math.max(0, Math.min(100, Number(d.liveScore ?? 50)));
  const raw = Math.max(0, Math.min(100, Number(d.liveScoreRaw ?? score)));
  const slope = Number(d.liveScoreSlope10s ?? 0);
  const histRaw = Array.isArray(d.liveScoreHistory60) ? d.liveScoreHistory60 : [];
  const hist = histRaw.length > 0 ? histRaw.slice(-60).map(v => Math.max(0, Math.min(100, Number(v) || 0))) : [score];
  const reasonZh = String(d.liveScoreReasonZh || '⚪ 觀測待命中');
  const dropAlert = !!d.scoreDropAlert;
  const consecLow = Number(d.consecutiveLowSec ?? (d.liveVitality && d.liveVitality.consecutiveLowSec) ?? 0);
  const survRec = !!d.survivalRecommended || score < 40;
  const lv = d.liveVitality || {};
  const sig = `${score.toFixed(1)}|${raw.toFixed(0)}|${slope.toFixed(1)}|${reasonZh}|${dropAlert ? 1 : 0}|${consecLow}|${survRec ? 1 : 0}|${hist.length}|${hist[hist.length - 1].toFixed(1)}|${lv.sampleCount || 0}`;
  if (sig === lastVitalitySig) return; // Zero jitter: only touch DOM on 1 Hz ticks
  lastVitalitySig = sig;

  const cs = vitalityColorSet(score);
  const card = document.getElementById('liveVitalityCard');
  if (card) card.style.borderColor = dropAlert ? '#ef4444' : cs.cardBorder;

  const titleEl = document.getElementById('vitTitle');
  if (titleEl) titleEl.style.color = cs.hex;

  const scoreNum = document.getElementById('vitScoreNum');
  if (scoreNum) { scoreNum.textContent = String(Math.round(score)); scoreNum.style.color = cs.hex; }

  const scoreBadge = document.getElementById('vitScoreBadge');
  if (scoreBadge) { scoreBadge.style.background = cs.bg; scoreBadge.style.borderColor = cs.border; }

  const rawText = document.getElementById('vitRawText');
  if (rawText) rawText.textContent = `raw ${Math.round(raw)}`;

  const slopeEl = document.getElementById('vitSlopePill');
  if (slopeEl) {
    if (slope >= 1.5) {
      slopeEl.textContent = `▲ +${slope.toFixed(1)} /10s`;
      slopeEl.style.color = '#22c55e';
    } else if (slope <= -1.5) {
      slopeEl.textContent = `▼ ${slope.toFixed(1)} /10s`;
      slopeEl.style.color = '#ef4444';
    } else {
      slopeEl.textContent = `▶ ${slope >= 0 ? '+' : ''}${slope.toFixed(1)} /10s`;
      slopeEl.style.color = '#94a3b8';
    }
  }

  const reasonEl = document.getElementById('vitReasonPill');
  if (reasonEl) {
    reasonEl.textContent = reasonZh;
    reasonEl.style.background = cs.bg;
    reasonEl.style.borderColor = cs.border;
  }

  const gTop = document.getElementById('vitGradTop');
  const gMid = document.getElementById('vitGradMid');
  const gBot = document.getElementById('vitGradBot');
  if (gTop) gTop.setAttribute('stop-color', cs.hex);
  if (gMid) gMid.setAttribute('stop-color', cs.hex);
  if (gBot) gBot.setAttribute('stop-color', cs.hex);

  // Build right-aligned 60-slot SVG path (-60s -> NOW, Y 0..100 -> SVG 90..0)
  const W = 480, H = 90, MAX_SLOTS = 60;
  const n = hist.length;
  const pts = [];
  for (let i = 0; i < n; i++) {
    const slot = (MAX_SLOTS - n) + i;
    const x = (slot / (MAX_SLOTS - 1)) * W;
    const y = (1 - hist[i] / 100) * H;
    pts.push([x, y]);
  }
  const lineMain = document.getElementById('vitLineMain');
  const lineGlow = document.getElementById('vitLineGlow');
  const areaFill = document.getElementById('vitAreaFill');
  if (pts.length >= 2) {
    const lineD = pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' ');
    const areaD = `${lineD} L${pts[pts.length - 1][0].toFixed(1)} ${H} L${pts[0][0].toFixed(1)} ${H} Z`;
    if (lineMain) { lineMain.setAttribute('d', lineD); lineMain.setAttribute('stroke', cs.hex); }
    if (lineGlow) { lineGlow.setAttribute('d', lineD); lineGlow.setAttribute('stroke', cs.glow); }
    if (areaFill) areaFill.setAttribute('d', areaD);
  } else {
    if (lineMain) lineMain.setAttribute('d', '');
    if (lineGlow) lineGlow.setAttribute('d', '');
    if (areaFill) areaFill.setAttribute('d', '');
  }

  const dot = document.getElementById('vitNowDot');
  if (dot) {
    const lastVal = hist[hist.length - 1];
    dot.style.top = `${(100 - lastVal).toFixed(1)}%`;
    dot.style.borderColor = cs.hex;
    dot.style.boxShadow = `0 0 0 4px ${cs.halo}`;
  }

  const subEl = document.getElementById('vitSubScores');
  if (subEl) {
    const sp = Math.round(Number(lv.sProgress || 0));
    const ss = Math.round(Number(lv.sSafety || 0));
    const st = Math.round(Number(lv.sStage || 0));
    const ps = Math.round(Number(lv.pStall || 0));
    const sb = Math.round(Number(lv.survivalBounce || 0));
    let txt = `進度 ${sp}/60 · 安全 ${ss}/25 · 階段 ${st}/15`;
    if (ps > 0) txt += ` · 懲罰 -${ps}`;
    if (sb > 0) txt += ` · 反彈 +${sb}`;
    subEl.textContent = txt;
  }

  const survEl = document.getElementById('vitSurvivalPill');
  if (survEl) survEl.style.display = survRec ? 'inline-flex' : 'none';

  const alertEl = document.getElementById('vitDropAlert');
  const alertTxt = document.getElementById('vitDropAlertText');
  if (alertEl) alertEl.style.display = dropAlert ? 'flex' : 'none';
  if (alertTxt && dropAlert) {
    alertTxt.textContent = `V(t) < 30 已持續 ${consecLow}s · 疑似卡死、落水或誤開選單，建議立即觸發活命 SF`;
  }
}

let vitality1HzBusy = false;
async function pollLiveVitality1Hz() {
  if (vitality1HzBusy || document.hidden || curTab !== 'models') return;
  if (Date.now() - lastV22StatusAt < 900) return;
  vitality1HzBusy = true;
  try {
    const r = await fetch('/api/v3/status', { cache: 'no-store' });
    if (r.ok) {
      const data = await r.json();
      lastV22StatusAt = Date.now();
      renderLiveVitalitySparkline(data);
    }
  } catch (_) {
  } finally {
    vitality1HzBusy = false;
  }
}

function renderV22Models(d) {
  if (!d || !d.ok) return;
  lastV22Data = d;
  lastV22StatusAt = Date.now();
  renderLiveVitalitySparkline(d);
  const isV22 = (d.isV3Mode ?? d.isV22Mode) !== false;
  const v22El = document.getElementById('v22Panel');
  const v1El = document.getElementById('v1Panel');
  if (v22El) v22El.style.display = isV22 ? 'flex' : 'none';
  if (v1El) v1El.style.display = isV22 ? 'none' : 'flex';

  const eb = document.getElementById('mEngineBadge');
  const modelVer = String(d.modelVersion || (d.isV3 !== false ? 'V3.3-FlowWarp-PhysRisk' : 'V3-Legacy'));
  if (eb) eb.textContent = isV22 ? `🧠 ${modelVer}` : '🎛️ V1 混合感知引擎';
  const meaning = webBuildCausalMeaning(d);
  const sp = document.getElementById('mSpeedPill');
  if (sp) {
    const cr = Number(d.closingRateC || 0);
    sp.textContent = meaning.spd.isIdle
      ? meaning.spd.badgeZh
      : `${meaning.spd.badgeZh} • 逼近 ${cr >= 0 ? '+' : ''}${cr.toFixed(2)}`;
    sp.style.color = meaning.spd.color;
  }

  // Update Causal Decision Banner ("Why This Action Now?")
  const whyBox = document.getElementById('aiWhyBanner');
  const whyCat = document.getElementById('aiWhyCatPill');
  const whySync = document.getElementById('aiWhySyncPill');
  const whyHead = document.getElementById('aiWhyHeadline');
  const whySub = document.getElementById('aiWhySubline');
  if (whyBox) whyBox.style.borderLeftColor = meaning.accent;
  if (whyCat) {
    whyCat.textContent = meaning.catZh;
    whyCat.style.borderColor = meaning.accent;
  }
  if (whySync) {
    whySync.textContent = `🧭 小地圖↔3D: ${meaning.gps.syncPillZh}`;
    whySync.style.color = meaning.gps.syncColor;
    whySync.style.borderColor = meaning.gps.syncBorder;
  }
  if (whyHead) whyHead.textContent = meaning.headlineZh;
  if (whySub) whySub.textContent = meaning.sublineZh;
  const regBadge = document.getElementById('mRegressBadge');
  if (regBadge) {
    const regCnt = Number(d.stageRegressionCount || 0);
    regBadge.textContent = `🔄 倒退: ${regCnt}`;
    regBadge.style.borderColor = regCnt > 0 ? '#ef4444' : '#22c55e';
    regBadge.style.color = regCnt > 0 ? '#fecaca' : '#86efac';
    regBadge.style.background = regCnt > 0 ? '#7f1d1d' : '#0f172a';
  }
  const rs = document.getElementById('mRunState');
  const vlmTuning = !!(d.vlmTuningActive || (d.mapSearch && d.mapSearch.isRunning) || d.mapSearchRunning || (lite && (lite.vlmTuningActive || lite.mapSearchRunning)));
  const mapRunning = !!((d.mapSearch && d.mapSearch.isRunning) || d.mapSearchRunning || (lite && lite.mapSearchRunning));
  if (rs) {
    if (d.humanTakeover) { rs.textContent = '🎮 手把接管'; rs.style.color = '#fb923c'; }
    else if (vlmTuning) {
      rs.textContent = mapRunning ? '⚡ VLM 地圖搜尋' : '⚡ VLM 調適中';
      rs.style.color = '#22d3ee';
    }
    else if (d.aiRunning) { rs.textContent = '⚡ V3 AI 推論中'; rs.style.color = '#4ade80'; }
    else if (d.perceptionRunning) { rs.textContent = '👁️ V3 感知預覽中（AI 待機）'; rs.style.color = '#38bdf8'; }
    else { rs.textContent = '⏹ 感知已停止（0% ANE）'; rs.style.color = '#94a3b8'; }
  }
  const vMs = Number(d.visionMs || 0), wMs = Number(d.wmMs || 0), tMs = Number(d.aneMs || (vMs + wMs));
  const hz = tMs > 0.2 ? Math.min(999, Math.round(1000 / tMs)) : 0;
  const lp = document.getElementById('mLatPill');
  if (lp) lp.textContent = tMs > 0.1 ? `Vision ${vMs.toFixed(1)}ms • WM ${wMs.toFixed(1)}ms (${hz}Hz)` : 'Vision -ms • WM -ms';
  if (!isV22) return;
  syncV3ConfigUI(d);

  // Depth L/C/R
  const lcr = d.depthClearanceLCR || [0.85, 0.85, 0.85];
  setGaugeBar('barDepL', 'txtDepL', lcr[0], clrBarColor(lcr[0]));
  setGaugeBar('barDepC', 'txtDepC', lcr[1], clrBarColor(lcr[1]));
  setGaugeBar('barDepR', 'txtDepR', lcr[2], clrBarColor(lcr[2]));
  const ds = document.getElementById('mDepSummary');
  if (ds) ds.textContent = `L${Math.round(lcr[0]*100)} / C${Math.round(lcr[1]*100)} / R${Math.round(lcr[2]*100)}%`;
  const pq = document.getElementById('mPercQuick');
  if (pq) pq.textContent = `L${Math.round(lcr[0]*100)}/C${Math.round(lcr[1]*100)}/R${Math.round(lcr[2]*100)}% • 路心 ${Number(d.roadCenterX||0)>=0?'+':''}${Number(d.roadCenterX||0).toFixed(2)} • ${meaning.gps.gpsBadgeZh}`;

  // SemSeg summary
  const ss = document.getElementById('mSemSummary');
  if (ss) ss.textContent = `${d.hasRoad ? '有路' : '無路'} (${Number(d.roadCenterX||0)>=0?'+':''}${Number(d.roadCenterX||0).toFixed(2)}) • 水域 ${Math.round(Number(d.waterFrac||0)*100)}%`;

  // Traj5 + Detections
  const dets = Array.isArray(d.detections) ? d.detections : [];
  const dc = document.getElementById('mDetCnt');
  if (dc) dc.textContent = `偵測 ${dets.length} 件 • 軌跡 ${(d.traj5||[]).length} 點`;
  const tf = document.getElementById('mTrajFoot');
  if (tf) tf.textContent = `路心 ${Number(d.roadCenterX||0)>=0?'+':''}${Number(d.roadCenterX||0).toFixed(2)} • ${meaning.gps.gpsBadgeZh} • ${meaning.gps.syncPillZh}`;
  if (!percRow1Collapsed) drawModelTrajCanvas(d);
  if (v3OverlayOn) drawV3VideoOverlay(d);

  // S1 Top-3 Vertical Column (Highest 3 Probabilities Only)
  const s1q = document.getElementById('mS1Qte');
  if (s1q) {
    const q = String(d.s1QTE || 'none');
    const qZh = WEB_QTE_ZH[q] || q;
    s1q.textContent = q === 'none' ? 'QTE: 無提示' : `⚡ QTE: ${qZh} (${Math.round(Number(d.qteConfidence||0)*100)}%)`;
    s1q.style.color = q === 'none' ? '#94a3b8' : '#f472b6';
  }
  const s1v = document.getElementById('mS1Vlm');
  if (s1v) s1v.style.display = d.needsVLMMenuAssist ? 'inline-block' : 'none';
  const probs = d.s1StateProbs13 || [];
  const t3El = document.getElementById('s1Top3Col');
  if (t3El) {
    const warnIdx = new Set([5, 6, 7, 8, 10]);
    const ranked = S1_ZH_LABELS.map((lbl, i) => ({
      i, lbl, p: Math.max(0, Math.min(1, Number(probs[i] || 0)))
    })).sort((a, b) => b.p - a.p).slice(0, 3);
    const t3Html = ranked.map((item, rank) => {
      const pct = Math.round(item.p * 100);
      const isWarn = warnIdx.has(item.i) && item.p >= 0.40;
      const cls = rank === 0 ? (isWarn ? 's1-t3-row warn' : 's1-t3-row rank1') : 's1-t3-row';
      const col = rank === 0 ? (isWarn ? '#fb923c' : '#22c55e') : '#38bdf8';
      return `<div class="${cls}">
        <div class="s1-t3-hd">
          <span><span class="mono" style="color:#94a3b8;font-size:10px;margin-right:4px;">#${rank + 1}</span>${item.lbl}</span>
          <span class="mono" style="color:${rank === 0 ? '#fff' : '#cbd5e1'}">${pct}%</span>
        </div>
        <div class="m-btrack" style="height:${rank === 0 ? 8 : 6}px;"><div class="m-bfill" style="width:${pct}%;background:${col};"></div></div>
      </div>`;
    }).join('');
    if (t3El.dataset.h !== t3Html) { t3El.dataset.h = t3Html; t3El.innerHTML = t3Html; }
  }

  // S0 Confidence Gauges & Safety Flags
  const fsm = document.getElementById('mFsmPill');
  if (fsm) {
    const rawFsmTag = (d.minimalFSM && d.minimalFSM.active && d.minimalFSM.lastTag) ? d.minimalFSM.lastTag : (d.fsmOverride || 'IDLE');
    fsm.textContent = rawFsmTag === 'IDLE' ? '⚪ 待命' : webFriendlyTagZh(rawFsmTag);
    fsm.style.color = (rawFsmTag && rawFsmTag !== 'IDLE' && rawFsmTag !== 'NONE') ? '#86efac' : '#38bdf8';
  }
  setGaugeBar('barRisk', 'txtRisk', d.riskProbCal, Number(d.riskProbCal||0) > 0.5 ? '#ef4444' : '#f59e0b');
  setGaugeBar('barActConf', 'txtActConf', d.actConf, '#22c55e');
  setGaugeBar('barOod', 'txtOod', d.oodConf, '#22d3ee');
  setGaugeBar('barStuck', 'txtStuck', d.stuckProb, Number(d.stuckProb||0) > 0.5 ? '#f97316' : '#facc15');
  setGaugeBar('barRmse', 'txtRmse', Math.min(1, Number(d.latentRmse||0)), '#a855f7', '', true);
  const txtRmse = document.getElementById('txtRmse');
  if (txtRmse) txtRmse.textContent = Number(d.latentRmse || 0).toFixed(2);
  setGaugeBar('barEgoSpeed', 'txtEgoSpeed', meaning.spd.cal01, meaning.spd.color, '', true);
  const txtSpd = document.getElementById('txtEgoSpeed');
  if (txtSpd) {
    txtSpd.textContent = meaning.spd.gaugeZh;
    txtSpd.style.color = meaning.spd.color;
  }
  const sf = document.getElementById('mSafetyFlags');
  const mf = d.minimalFSM || {};
  const gf = mf.guardFlags || {};
  const npOv = (webFsmOverrides && webFsmOverrides.nodeParams) || {};
  const drvOv = npOv.opt_a_toggle_shield || npOv.opt_a_driving_shield || {};
  const ovFullSF = Number(drvOv.takeoverActConf ?? 1.01) >= 1.005 || Number(drvOv.takeoverOodConf ?? 1.01) >= 1.005;
  const isFullSFNow = Boolean(d.fullSFTakeover || mf.fullSFTakeover || (mf.active && !mf.dryRun && ovFullSF));
  const lblAct = document.getElementById('lblActConf');
  const lblOod = document.getElementById('lblOod');
  if (lblAct) lblAct.textContent = isFullSFNow ? '動作信心(Shadow)' : '動作信心';
  if (lblOod) lblOod.textContent = isFullSFNow ? 'OOD(Shadow)' : '分佈 OOD';
  if (sf) {
    const flags = [];
    if (d.safetyBrakeActive) flags.push('<span class="pill" style="background:#7f1d1d;color:#fecaca;">🚨 安全急煞</span>');
    if (isFullSFNow) {
      flags.push('<span class="pill" style="background:#083344;color:#a5f3fc;border:1px solid #22d3ee;">🤖 100% SF 接管 (V3.3 僅感知)</span>');
    } else if (d.lowConfCaution) {
      flags.push('<span class="pill" style="background:#78350f;color:#fde68a;">⚠️ 低信心減速</span>');
    }
    if (mf.emergencyStop) flags.push(`<span class="pill" style="background:#7f1d1d;color:#fecaca;">🛑 GF急停 (${esc(mf.stopReason || 'STOP')})</span>`);
    if (gf.k3NeedsHotwire) flags.push('<span class="pill" style="background:#78350f;color:#fde68a;">🔑 K3 需點火</span>');
    if (gf.actionMaskStage && gf.actionMaskStage !== 'none') {
      flags.push(`<span class="pill" style="background:#083344;color:#a5f3fc;border:1px solid #22d3ee;">🛡️ K6:${esc(gf.actionMaskStage)}</span>`);
    }
    const sfHtml = flags.join('');
    if (sf.dataset.h !== sfHtml) { sf.dataset.h = sfHtml; sf.innerHTML = sfHtml; }
  }
  const ex = document.getElementById('mExplainZh');
  if (ex) ex.textContent = meaning.headlineZh;

  renderTab1SfCockpit(d);
  renderXpuLiveStrip(lastXpuData);

  const mobEng = document.getElementById('mobEnginePill');
  if (mobEng) {
    const bv = d.bev25cm || {};
    const depEng = String(bv.activeDepthEngine || (bv.sharpDepthV2Active ? 'V2_SHARP' : '')).toUpperCase();
    const isV2 = !depEng || depEng.includes('SHARP');
    const isV4 = bv.flashOccActive !== false;
    mobEng.textContent = (isV2 ? 'V2' : 'DAV2') + (isV4 ? '+V4' : '');
  }

  // Keep zero-leak Depth & SemSeg canvas loops active when row1 is expanded, mobile unified view is active, OR overlay needs them
  v22PreviewsReady = !!(d.hasDepthPreview || d.hasSemSegPreview);
  if (v22PreviewsReady && (isMobUnified() || !percRow1Collapsed || (v3OverlayOn && (v3OverlayLayers.depth || v3OverlayLayers.sem || v3OverlayLayers.nav)))) {
    startV22ImgLoops();
  }
}

let v22PreviewsReady = false;
const v22ImgBusy = {};
const v22ImgTimers = {};
const V22_IMG_TARGET_MS = 90; // ~11 FPS zero-leak fetch+ImageBitmap loop (zero Blink MemoryCache growth!)

function shouldRunV22Canvas(overlaySlot) {
  if (document.hidden || h264PausedByOcclusion || !v22PreviewsReady) return false;
  const needCard = isMobUnified() || (curTab === 'models' && !percRow1Collapsed);
  const needOverlay = (v3OverlayOn && !videoHidden && (
    (overlaySlot === 'depth' && (v3OverlayLayers.depth || v3OverlayLayers.nav))
    || (overlaySlot === 'sem' && (v3OverlayLayers.sem || v3OverlayLayers.nav))
  ));
  return needCard || needOverlay;
}

async function refreshV22Canvas(canvasId, phId, url, overlaySlot) {
  if (v22ImgBusy[canvasId] || !shouldRunV22Canvas(overlaySlot)) return;
  v22ImgBusy[canvasId] = true;
  const startedAt = performance.now();
  let bmp = null;
  try {
    const r = await fetch(url, { cache: 'no-store' });
    if (r.ok && r.status === 200) {
      const blob = await r.blob();
      if (blob.size > 64) {
        bmp = await createImageBitmap(blob);
        // Draw into card canvas if visible
        if (isMobUnified() || (curTab === 'models' && !percRow1Collapsed)) {
          const cv = document.getElementById(canvasId);
          const ph = document.getElementById(phId);
          if (cv) {
            if (cv.width !== bmp.width || cv.height !== bmp.height) {
              cv.width = bmp.width; cv.height = bmp.height;
            }
            cv.getContext('2d').drawImage(bmp, 0, 0);
            if (cv.style.display !== 'block') cv.style.display = 'block';
          }
          if (ph && ph.style.display !== 'none') ph.style.display = 'none';
        }
        // Keep single deterministic bitmap for AR overlay (immediately closing previous bitmap -> ZERO leak!)
        if (v3OverlayOn && !videoHidden) {
          if (overlaySlot === 'depth') {
            if (ovDepthBmp) { try { ovDepthBmp.close(); } catch (_) {} }
            ovDepthBmp = bmp;
            bmp = null;
          } else if (overlaySlot === 'sem') {
            if (ovSemBmp) { try { ovSemBmp.close(); } catch (_) {} }
            ovSemBmp = bmp;
            bmp = null;
          }
          if (lastV22Data) drawV3VideoOverlay(lastV22Data);
        }
      }
    }
  } catch (_) {
  } finally {
    if (bmp) { try { bmp.close(); } catch (_) {} }
    v22ImgBusy[canvasId] = false;
    if (shouldRunV22Canvas(overlaySlot)) {
      const elapsed = performance.now() - startedAt;
      const delay = Math.max(20, V22_IMG_TARGET_MS - elapsed);
      clearTimeout(v22ImgTimers[canvasId]);
      v22ImgTimers[canvasId] = setTimeout(() => refreshV22Canvas(canvasId, phId, url, overlaySlot), delay);
    }
  }
}

function startV22ImgLoops() {
  refreshV22Canvas('cV22Depth', 'phV22Depth', '/api/v3/depth.jpg', 'depth');
  refreshV22Canvas('cV22Sem', 'phV22Sem', '/api/v3/semseg.jpg', 'sem');
}

function stopV22ImgLoops() {
  Object.keys(v22ImgTimers).forEach(k => { clearTimeout(v22ImgTimers[k]); delete v22ImgTimers[k]; });
}

let v22Busy = false;
async function pollV22Models() {
  const want = !document.hidden && !h264PausedByOcclusion && (curTab === 'models' || v3OverlayOn);
  if (v22Busy || !want) return;
  v22Busy = true;
  try {
    const r = await fetch('/api/v3/status', { cache: 'no-store' });
    if (r.ok) renderV22Models(await r.json());
  } catch (_) {
  } finally {
    v22Busy = false;
  }
}

function syncModelsPoll() {
  const want = !document.hidden && !h264PausedByOcclusion && (curTab === 'models' || v3OverlayOn);
  if (want && !v22PollTimer) {
    pollV22Models();
    v22PollTimer = setInterval(pollV22Models, 140); // ~7 Hz steady telemetry & overlay
    if (v22PreviewsReady) startV22ImgLoops();
  } else if (!want && v22PollTimer) {
    clearInterval(v22PollTimer);
    v22PollTimer = null;
    stopV22ImgLoops();
  }
}

let webDepthEnabled = true;
let webDepthStreamActive = false;
let webDepthEpoch = 0;
function stopWebDepthStream() {
  const img = document.getElementById('iDepth');
  if (img && img.src) {
    img.removeAttribute('src');
    img.style.display = 'none';
  }
  webDepthStreamActive = false;
}
function toggleWebDepth() {
  webDepthEnabled = !webDepthEnabled;
  const btn = document.getElementById('btnToggleDepth');
  const ph = document.getElementById('depthPlaceholder');
  if (btn) btn.textContent = webDepthEnabled ? '關' : '開';
  if (!webDepthEnabled) {
    stopWebDepthStream();
    if (ph) { ph.style.display = 'block'; ph.textContent = '🧱 Depth 4Hz+GPU 已暫停'; }
  } else {
    syncWebDepthStream();
  }
}
function syncWebDepthStream() {
  const img = document.getElementById('iDepth');
  const ph = document.getElementById('depthPlaceholder');
  if (!img) return;
  const want = curTab === 'spatial' && webDepthEnabled && !document.hidden && lite.connected && lite.webLiveEnabled !== false;
  if (!want) {
    if (webDepthStreamActive) stopWebDepthStream();
    if (ph && !webDepthEnabled) { ph.style.display = 'block'; ph.textContent = '🧱 Depth 4Hz+GPU 已暫停'; }
    return;
  }
  if (webDepthStreamActive) return;
  webDepthStreamActive = true;
  img.onload = () => {
    img.style.display = 'block';
    if (ph) ph.style.display = 'none';
  };
  img.onerror = () => {
    webDepthStreamActive = false;
    setTimeout(syncWebDepthStream, 800);
  };
  img.src = '/api/depth.mjpg?s=' + (++webDepthEpoch);
}

async function toggleFsdHud() {
  const next = !isFsdHudActive();
  fsdHudUserPref = next;
  updateFsdButton();
  await act('set_fsd_hud', { enabled: next });
}

function fsdThreatCol(t) {
  if (t === 'RED') return '#ff3d3d';
  if (t === 'ORANGE') return '#ff9f1c';
  return '#fde047';
}

function fsdRailCol(k) {
  if (k === 'YELLOW') return '#facc15';
  if (k === 'WHITE') return '#f8fafc';
  if (k === 'CURB') return '#fb923c';
  return '#22d3ee';
}

function drawFsdHud(payload) {
  const box = document.getElementById('vbox');
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const bw = Math.max(320, box.clientWidth);
  const bh = Math.max(180, box.clientHeight);
  if (cFsdHud.width !== Math.round(bw * dpr) || cFsdHud.height !== Math.round(bh * dpr)) {
    cFsdHud.width = Math.round(bw * dpr);
    cFsdHud.height = Math.round(bh * dpr);
  }
  const ctx = cFsdHud.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, bw, bh);

  // Fit exact 16:9 rect inside vbox so overlay stays pixel-locked to game video
  const aspect = 16 / 9;
  let vx = 0, vy = 0, vw = bw, vh = bh;
  if (bw / bh > aspect) {
    vh = bh; vw = bh * aspect; vx = (bw - vw) * 0.5;
  } else {
    vw = bw; vh = bw / aspect; vy = (bh - vh) * 0.5;
  }
  ctx.translate(vx, vy);

  const fsd = payload && payload.fsd;
  if (!fsd || !fsd.available || !fsd.lane || !(fsd.lane.ys || []).length) {
    ctx.fillStyle = 'rgba(2,6,23,0.72)';
    ctx.fillRect(vw * 0.5 - 125, vh - 28, 250, 20);
    ctx.fillStyle = '#38bdf8';
    ctx.font = 'bold 11px ui-monospace,monospace';
    ctx.textAlign = 'center';
    ctx.fillText('🛣️ FSD 214×120 預熱中 (等待 Depth/YOLO)...', vw * 0.5, vh - 14);
    ctx.restore();
    return;
  }

  const lane = fsd.lane;
  const s0 = fsd.s0 || {};
  const obsList = fsd.obstacles || [];
  const ys = lane.ys || [];
  const lx = lane.leftX || [];
  const rx = lane.rightX || [];
  const cxArr = lane.centerX || [];
  const spArr = lane.safePathX || [];
  const n = Math.min(ys.length, lx.length, rx.length);

  // 1. Perspective Corridor Fill
  if (n >= 2) {
    ctx.beginPath();
    ctx.moveTo(vw * lx[n - 1], vh * ys[n - 1]);
    for (let i = n - 2; i >= 0; i--) ctx.lineTo(vw * lx[i], vh * ys[i]);
    for (let i = 0; i < n; i++) ctx.lineTo(vw * rx[i], vh * ys[i]);
    ctx.closePath();
    const grad = ctx.createLinearGradient(0, vh * ys[0], 0, vh * ys[n - 1]);
    const isRed = s0.isFlatWall || (s0.minCorridorDistM || 40) < 8.0;
    const isOrg = (s0.minCorridorDistM || 40) < 16.0;
    const rgb = isRed ? '239,68,68' : (isOrg ? '249,115,22' : '34,225,155');
    grad.addColorStop(0, `rgba(${rgb},0.06)`);
    grad.addColorStop(1, `rgba(${rgb},0.26)`);
    ctx.fillStyle = grad;
    ctx.fill();

    // Perspective distance rungs
    ctx.strokeStyle = 'rgba(255,255,255,0.14)';
    ctx.lineWidth = 1;
    for (let i = 1; i < n - 1; i += 2) {
      ctx.beginPath();
      ctx.moveTo(vw * lx[i], vh * ys[i]);
      ctx.lineTo(vw * rx[i], vh * ys[i]);
      ctx.stroke();
    }

    // Left & Right rails
    const drawRail = (arr, col) => {
      ctx.beginPath();
      ctx.moveTo(vw * arr[0], vh * ys[0]);
      for (let i = 1; i < n; i++) ctx.lineTo(vw * arr[i], vh * ys[i]);
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.8;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.stroke();
    };
    drawRail(lx, fsdRailCol(lane.leftType));
    drawRail(rx, fsdRailCol(lane.rightType));

    // Dashed centerline
    if (cxArr.length === n) {
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.moveTo(vw * cxArr[0], vh * ys[0]);
      for (let i = 1; i < n; i++) ctx.lineTo(vw * cxArr[i], vh * ys[i]);
      ctx.strokeStyle = 'rgba(255,255,255,0.38)';
      ctx.lineWidth = 1.3;
      ctx.stroke();
      ctx.restore();
    }

    // Highlighted GREEN Navigation Route on Gameplay Video
    if (spArr.length === n) {
      const pCol = '#22ff66';
      ctx.beginPath();
      ctx.moveTo(vw * spArr[n - 1], vh * ys[n - 1]);
      for (let i = n - 2; i >= 0; i--) ctx.lineTo(vw * spArr[i], vh * ys[i]);
      ctx.strokeStyle = pCol + '44';
      ctx.lineWidth = 6.5;
      ctx.stroke();
      ctx.strokeStyle = pCol;
      ctx.lineWidth = 2.4;
      ctx.stroke();
    }

    // Aim reticle at y=0.56
    const ax = vw * (lane.aimX ?? 0.5), ay = vh * 0.56;
    ctx.strokeStyle = '#fde047';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(ax, ay, 8, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(ax - 12, ay); ctx.lineTo(ax + 12, ay);
    ctx.moveTo(ax, ay - 12); ctx.lineTo(ax, ay + 12);
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }

  // 2. Fused Obstacles (3D Depth Contours + Corner-Bracketed YOLO+Depth Boxes)
  ctx.font = 'bold 10px ui-monospace,monospace';
  ctx.textAlign = 'left';
  obsList.forEach(o => {
    const col = fsdThreatCol(o.threat);
    const x1 = vw * o.x1, y1 = vh * o.y1, w = Math.max(8, vw * (o.x2 - o.x1)), h = Math.max(8, vh * (o.y2 - o.y1));
    const cnt = o.contour || [];
    if (cnt.length >= 3) {
      ctx.beginPath();
      ctx.moveTo(vw * cnt[0][0], vh * cnt[0][1]);
      for (let i = 1; i < cnt.length; i++) ctx.lineTo(vw * cnt[i][0], vh * cnt[i][1]);
      ctx.closePath();
      ctx.fillStyle = col + (o.source === 'DEPTH_WALL' ? '3d' : '30');
      ctx.fill();
      ctx.strokeStyle = col;
      ctx.lineWidth = o.inCorridor ? 2.4 : 1.6;
      ctx.stroke();
    } else {
      ctx.fillStyle = col + (o.inCorridor ? '28' : '14');
      ctx.fillRect(x1, y1, w, h);
      ctx.strokeStyle = col + '88';
      ctx.lineWidth = 1.1;
      ctx.strokeRect(x1, y1, w, h);
      const br = Math.min(12, Math.min(w, h) * 0.28);
      ctx.strokeStyle = col;
      ctx.lineWidth = o.inCorridor ? 2.6 : 1.8;
      ctx.beginPath();
      ctx.moveTo(x1, y1 + br); ctx.lineTo(x1, y1); ctx.lineTo(x1 + br, y1);
      ctx.moveTo(x1 + w - br, y1); ctx.lineTo(x1 + w, y1); ctx.lineTo(x1 + w, y1 + br);
      ctx.moveTo(x1, y1 + h - br); ctx.lineTo(x1, y1 + h); ctx.lineTo(x1 + br, y1 + h);
      ctx.moveTo(x1 + w - br, y1 + h); ctx.lineTo(x1 + w, y1 + h); ctx.lineTo(x1 + w, y1 + h - br);
      ctx.stroke();
    }
    const tag = `${o.label}${o.source === 'YOLO+DEPTH' ? '' : ' 3D'} ${Number(o.distM || 0).toFixed(1)}m${o.ttcS ? ' TTC' + Number(o.ttcS).toFixed(1) + 's' : ''}`;
    const tw = ctx.measureText(tag).width + 8;
    const tx = Math.max(4, Math.min(vw - tw - 4, x1 + w * 0.5 - tw * 0.5));
    const ty = Math.max(14, y1 - 3);
    ctx.fillStyle = col;
    ctx.fillRect(tx, ty - 11, tw, 13);
    ctx.fillStyle = o.threat === 'RED' ? '#fff' : '#020617';
    ctx.fillText(tag, tx + 4, ty - 1);
  });

  // 2b. Intent Target Lock & Curved Lane-Endpoint-to-Target Guidance Connector!
  const target = payload && payload.intentTarget;
  const vision = payload && payload.vision;
  if (target && target.active) {
    const tx = vw * target.anchorX, ty = vh * target.anchorY;
    const sx = (n >= 2 && spArr.length === n) ? vw * spArr[0] : vw * 0.50;
    const sy = (n >= 2 && ys.length === n) ? vh * ys[0] : vh * 0.78;
    const cpx = sx * 0.35 + tx * 0.65;
    const cpy = Math.min(sy, ty) - Math.abs(tx - sx) * 0.16;

    // Glowing Bezier curve connecting lane endpoint -> locked target object
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.quadraticCurveTo(cpx, cpy, tx, ty);
    ctx.strokeStyle = 'rgba(255,56,204,0.35)';
    ctx.lineWidth = 7.5;
    ctx.lineCap = 'round';
    ctx.stroke();
    const gLine = ctx.createLinearGradient(sx, sy, tx, ty);
    gLine.addColorStop(0, '#34d399');
    gLine.addColorStop(0.55, '#ff38cc');
    gLine.addColorStop(1, '#facc15');
    ctx.setLineDash([7, 5]);
    ctx.strokeStyle = gLine;
    ctx.lineWidth = 2.8;
    ctx.stroke();
    ctx.restore();

    // Target box highlight
    const bx = vw * target.x1, by = vh * target.y1;
    const bbw = Math.max(16, vw * (target.x2 - target.x1));
    const bbh = Math.max(16, vh * (target.y2 - target.y1));
    ctx.save();
    ctx.fillStyle = 'rgba(255,56,204,0.13)';
    ctx.fillRect(bx, by, bbw, bbh);
    if (target.source === 'CLIP_TILE') ctx.setLineDash([6, 4]);
    ctx.strokeStyle = '#facc15';
    ctx.lineWidth = 2.5;
    ctx.strokeRect(bx, by, bbw, bbh);
    ctx.restore();

    // Ground-contact target lock ring + gold diamond
    ctx.strokeStyle = '#ff38cc'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(tx, ty, 10, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = '#facc15'; ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(tx, ty - 5.5); ctx.lineTo(tx + 5.5, ty); ctx.lineTo(tx, ty + 5.5); ctx.lineTo(tx - 5.5, ty);
    ctx.closePath(); ctx.fill(); ctx.stroke();

    // Floating target tag
    const tLbl = `🎯 ${target.targetLabel} • CLIP ${Number(target.clipScore || 0).toFixed(2)} • ${Number(target.distM || 0).toFixed(1)}m`;
    ctx.font = 'bold 10px ui-monospace,monospace';
    const ttw = ctx.measureText(tLbl).width + 10;
    const ttx = Math.max(6, Math.min(vw - ttw - 6, tx - ttw * 0.5));
    const tty = Math.max(18, by - 4);
    const tg = ctx.createLinearGradient(ttx, tty, ttx + ttw, tty);
    tg.addColorStop(0, '#facc15'); tg.addColorStop(1, '#f472b6');
    ctx.fillStyle = tg;
    ctx.fillRect(ttx, tty - 12, ttw, 14);
    ctx.fillStyle = '#020617'; ctx.textAlign = 'left';
    ctx.fillText(tLbl, ttx + 5, tty - 2);
  }

  // Clean video overlay: BEV radar + gyro + lane telemetry are rendered in the right side panel (#cSideBev)!
  ctx.restore();
  drawSideBev(fsd, target, payload);
}

const bevLayers = { road: true, car: true, person: true, obs: true };
let lastBevPayload = null;
function toggleBevLayer(k) {
  bevLayers[k] = !bevLayers[k];
  const mapId = { road: 'hlRoad', car: 'hlCar', person: 'hlPerson', obs: 'hlObs' };
  const el = document.getElementById(mapId[k]);
  if (el) el.classList.toggle('off', !bevLayers[k]);
  if (lastBevPayload) drawSideBev(lastBevPayload.fsd, lastBevPayload.intentTarget, lastBevPayload);
}
function classifyBevEntity(o) {
  const lbl = String(o.label || '').toUpperCase();
  if (/CAR|TRUCK|BUS|MOTORCYCLE|BICYCLE|BIKE|VAN|SUV|TAXI|BOAT|VEHICLE|TRAIN|AIRPLANE/.test(lbl)) return 'car';
  if (/PERSON|PEDESTRIAN|HUMAN|MAN|WOMAN|POLICE|NPC/.test(lbl)) return 'person';
  return 'obs';
}

function drawSideBev(fsd, target, payload) {
  lastBevPayload = payload || lastBevPayload;
  if (curTab !== 'spatial') return;
  const cv = document.getElementById('cSideBev');
  if (!cv) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const rw = Math.max(300, cv.clientWidth || 640);
  const rh = Math.max(260, cv.clientHeight || 300);
  if (cv.width !== Math.round(rw * dpr) || cv.height !== Math.round(rh * dpr)) {
    cv.width = Math.round(rw * dpr); cv.height = Math.round(rh * dpr);
  }
  const ctx = cv.getContext('2d');
  ctx.save(); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, rw, rh);

  // Clean dark background (Road/Movable Area = BLANK!)
  ctx.fillStyle = '#0b0f17';
  ctx.fillRect(0, 0, rw, rh);

  const s0 = (fsd && fsd.s0) || {};
  const mem = (fsd && fsd.bevMemory) || {};
  const occ = (payload && payload.occupancyGrid) || null;
  const memObs = (mem.obstacles && mem.obstacles.length) ? mem.obstacles : ((fsd && fsd.obstacles) || []);

  // Crisp square ±3.0m BEV (24x24 @ 25cm/cell, backed by ±12m internal memory!) centered cleanly in canvas
  const padTop = 22, padBot = 20;
  const side = Math.max(180, Math.min(rw - 40, rh - padTop - padBot));
  const x0 = Math.round((rw - side) * 0.5);
  const y0 = Math.round(padTop + (rh - padTop - padBot - side) * 0.5);
  const cx = x0 + side * 0.5, cy = y0 + side * 0.5;
  const maxDist = 3.0, cellN = 24;
  const cellPx = side / cellN;
  const pxPerM = (side * 0.5) / maxDist;
  const m2px = (latM, distM) => [
    cx + Math.max(-side * 0.5, Math.min(side * 0.5, latM * pxPerM)),
    cy + Math.max(-side * 0.5, Math.min(side * 0.5, -distM * pxPerM))
  ];

  // Blank road grid frame
  ctx.fillStyle = '#121722';
  ctx.fillRect(x0, y0, side, side);

  // Layer 1 (Base Map): Road/Movable = BLANK | Water = LIGHT BLUE | Obstacles = RED
  if (occ && occ.gridSize && occ.sparseCells && occ.sparseCells.length) {
    const gN = occ.gridSize, halfG = gN * 0.5, cM = occ.cellSizeM || 0.25;
    const dCellPx = Math.max(3, cM * pxPerM);
    for (const [idx, kind] of occ.sparseCells) {
      if (kind !== 2 && kind !== 3 && kind !== 5) continue; // kind===1 road stays BLANK!
      const gy = Math.floor(idx / gN), gx = idx % gN;
      const latM = ((gx + 0.5) - halfG) * cM;
      const distM = (halfG - (gy + 0.5)) * cM;
      if (Math.abs(distM) > maxDist || Math.abs(latM) > maxDist) continue;
      const [px, py] = m2px(latM, distM);
      if (kind === 3) {
        if (!bevLayers.road) continue;
        ctx.fillStyle = 'rgba(96,200,255,0.78)'; // Water = LIGHT BLUE
        ctx.fillRect(px - dCellPx * 0.5, py - dCellPx * 0.5, dCellPx, dCellPx);
      } else {
        if (!bevLayers.obs) continue;
        ctx.fillStyle = 'rgba(239,68,68,0.88)'; // Obstacles = RED
        ctx.fillRect(px - dCellPx * 0.5, py - dCellPx * 0.5, dCellPx, dCellPx);
      }
    }
  }

  // Layer 2 (Objects OVERWRITE Map State!): Cars, People/Police, Obstacles overwrite terrain cells!
  let cntCar = 0, cntPerson = 0, cntObs = 0;
  memObs.forEach(o => {
    const dm = Number(o.distM ?? 99);
    const lm = Number(o.lateralM ?? 0);
    const kind = classifyBevEntity(o);
    if (dm >= -12 && dm <= 12) {
      if (kind === 'car') cntCar++;
      else if (kind === 'person') cntPerson++;
      else cntObs++;
    }
    if (Math.abs(dm) > maxDist + 0.5 || Math.abs(lm) > maxDist + 0.5) return;
    if (!bevLayers[kind]) return;
    const [ox, oy] = m2px(lm, dm);
    ctx.save();
    ctx.globalAlpha = o.ghost ? Math.max(0.45, Number(o.alpha ?? 0.7)) : 0.96;
    if (kind === 'car') {
      const cw = Math.max(cellPx * 3, Math.min(cellPx * 9, (Number(o.widthM || 1.9) * pxPerM)));
      const ch = Math.max(cellPx * 5, Math.min(cellPx * 15, 3.8 * pxPerM));
      ctx.fillStyle = '#22c7f0';
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.4;
      ctx.fillRect(ox - cw * 0.5, oy - ch * 0.5, cw, ch);
      ctx.strokeRect(ox - cw * 0.5, oy - ch * 0.5, cw, ch);
      ctx.fillStyle = '#082f49'; ctx.font = 'bold 9.5px ui-monospace,monospace'; ctx.textAlign = 'center';
      ctx.fillText(`CAR ${dm.toFixed(1)}m`, ox, oy + 3);
    } else if (kind === 'person') {
      const isCop = /POLICE|COP/.test(String(o.label || '').toUpperCase());
      const ps = Math.max(cellPx * 1.8, 12);
      ctx.fillStyle = isCop ? '#ef4444' : '#facc15';
      ctx.strokeStyle = isCop ? '#3b82f6' : '#fef9c3';
      ctx.lineWidth = 2;
      ctx.fillRect(ox - ps * 0.5, oy - ps * 0.5, ps, ps);
      ctx.strokeRect(ox - ps * 0.5, oy - ps * 0.5, ps, ps);
      ctx.fillStyle = '#ffffff'; ctx.font = 'bold 9px ui-monospace,monospace'; ctx.textAlign = 'center';
      ctx.fillText(isCop ? 'COP' : 'PED', ox, oy - ps * 0.5 - 3);
    } else {
      const ow = Math.max(cellPx * 1.5, Math.min(side * 0.55, Number(o.widthM || 0.8) * pxPerM));
      const oh = Math.max(cellPx * 1.2, 10);
      ctx.fillStyle = 'rgba(239,68,68,0.92)';
      ctx.fillRect(ox - ow * 0.5, oy - oh * 0.5, ow, oh);
    }
    ctx.restore();
  });

  // Crisp 25cm grid lines (major line every 1m = 4 cells)
  for (let i = 0; i <= cellN; i++) {
    const isMajor = (i % 4 === 0);
    ctx.strokeStyle = isMajor ? 'rgba(148,163,184,0.28)' : 'rgba(148,163,184,0.09)';
    ctx.lineWidth = isMajor ? 1 : 0.6;
    const gx = x0 + i * cellPx, gy = y0 + i * cellPx;
    ctx.beginPath(); ctx.moveTo(gx, y0); ctx.lineTo(gx, y0 + side); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x0, gy); ctx.lineTo(x0 + side, gy); ctx.stroke();
  }
  ctx.strokeStyle = '#334155'; ctx.lineWidth = 1.5;
  ctx.strokeRect(x0, y0, side, side);

  // Axis meter labels (-3m..+3m)
  ctx.fillStyle = '#94a3b8'; ctx.font = 'bold 9px ui-monospace,monospace';
  [-3, -2, -1, 0, 1, 2, 3].forEach(m => {
    const [tx] = m2px(m, 0);
    ctx.textAlign = 'center';
    ctx.fillText(`${m >= 0 ? '+' : ''}${m}m`, tx, y0 + side + 13);
    if (m !== 0) {
      const [, ty] = m2px(0, m);
      ctx.textAlign = 'right';
      ctx.fillText(`${m > 0 ? '+' : ''}${m}m`, x0 - 4, ty + 3);
    }
  });

  // Layer 3 (NO side lanes!): Highlighted GREEN Nav Route + Short-Term Target + Own Steering Arc!
  const ownSteer = Math.max(-1, Math.min(1, Number(s0.steer || 0)));
  const navSteer = ownSteer; // Target & own steering align cleanly inside ±3m
  ctx.save();
  ctx.beginPath(); ctx.moveTo(cx, cy);
  let shortT = [cx, cy - 2.1 * pxPerM];
  for (let st = 1; st <= 10; st++) {
    const dm = st * 0.30;
    const ang = navSteer * 0.78 * (0.45 + 0.55 * (dm / 3.0));
    const pt = m2px(Math.sin(ang) * dm, Math.cos(ang) * dm);
    ctx.lineTo(pt[0], pt[1]);
    if (st === 7) shortT = pt;
  }
  ctx.strokeStyle = 'rgba(34,255,102,0.32)'; ctx.lineWidth = 7; ctx.lineCap = 'round'; ctx.stroke();
  ctx.strokeStyle = '#22ff66'; ctx.lineWidth = 2.6; ctx.stroke();

  // White Own Steering Projection Arc (expected to overlap short-term target tightly!)
  ctx.beginPath(); ctx.moveTo(cx, cy);
  for (let st = 1; st <= 10; st++) {
    const dm = st * 0.28;
    const ang = ownSteer * 0.78 * (0.45 + 0.55 * (dm / 2.8));
    const pt = m2px(Math.sin(ang) * dm, Math.cos(ang) * dm);
    ctx.lineTo(pt[0], pt[1]);
  }
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2.0; ctx.stroke();

  // Green Short-Term Target Crosshair
  ctx.strokeStyle = '#22ff66'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(shortT[0], shortT[1], 7, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(shortT[0] - 10, shortT[1]); ctx.lineTo(shortT[0] + 10, shortT[1]);
  ctx.moveTo(shortT[0], shortT[1] - 10); ctx.lineTo(shortT[0], shortT[1] + 10); ctx.stroke();
  ctx.fillStyle = '#22ff66'; ctx.font = 'bold 9px ui-monospace,monospace'; ctx.textAlign = 'left';
  ctx.fillText('TARGET', shortT[0] + 9, shortT[1] - 4);
  ctx.restore();

  // Ego triangle at center (0m, 0m)
  ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#22ff66'; ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.moveTo(cx, cy - 9); ctx.lineTo(cx - 6, cy + 6); ctx.lineTo(cx, cy + 3); ctx.lineTo(cx + 6, cy + 6); ctx.closePath();
  ctx.fill(); ctx.stroke();

  // Top header labels
  ctx.fillStyle = '#4ade80'; ctx.font = 'bold 10px ui-monospace,monospace'; ctx.textAlign = 'left';
  ctx.fillText('BEV ±3.0m (24×24 @ 25cm/格 • 記憶 ±12m)', 10, 14);
  ctx.textAlign = 'right'; ctx.fillStyle = '#94a3b8';
  ctx.fillText('留空:路  淺藍:水  紅:障  綠:導航目標  白:轉向', rw - 10, 14);
  ctx.restore();

  const elC = document.getElementById('cntCar'); if (elC) elC.textContent = String(cntCar);
  const elP = document.getElementById('cntPerson'); if (elP) elP.textContent = String(cntPerson);
  const elO = document.getElementById('cntObs'); if (elO) elO.textContent = String(cntObs);

  // Update Bottom Driving Control Signal Sliders Bar
  const thr = Math.max(0, Math.min(1, Number(s0.throttle || 0)));
  const brk = Math.max(0, Math.min(1, Number(s0.brake || 0)));
  const alignPct = Math.round(Math.max(0, Math.min(100, (1 - Math.min(1, Math.abs(ownSteer - navSteer))) * 100)));
  const sv = document.getElementById('slSteerVal'); if (sv) sv.textContent = (ownSteer >= 0 ? '+' : '') + ownSteer.toFixed(2);
  const sf = document.getElementById('slSteerFill');
  if (sf) {
    sf.style.left = ownSteer >= 0 ? '50%' : `${50 + ownSteer * 50}%`;
    sf.style.width = `${Math.abs(ownSteer) * 50}%`;
    sf.style.background = ownSteer >= 0 ? '#22c55e' : '#38bdf8';
  }
  const st = document.getElementById('slSteerThumb'); if (st) st.style.left = `${50 + ownSteer * 50}%`;
  const tv = document.getElementById('slThrVal'); if (tv) tv.textContent = `${Math.round(thr * 100)}%`;
  const tf = document.getElementById('slThrFill'); if (tf) tf.style.width = `${Math.round(thr * 100)}%`;
  const bv = document.getElementById('slBrkVal'); if (bv) bv.textContent = `${Math.round(brk * 100)}%`;
  const bf = document.getElementById('slBrkFill'); if (bf) bf.style.width = `${Math.round(brk * 100)}%`;
  const av = document.getElementById('slAlignVal'); if (av) av.textContent = `${alignPct}%`;
  const af = document.getElementById('slAlignFill'); if (af) af.style.width = `${alignPct}%`;

  const gyroEl = document.getElementById('spGyro');
  if (gyroEl && payload) {
    const yaw = Number(payload.gyroYawDeg || mem.headingDeg || 0);
    const sig = payload.turnSignal < 0 ? '⬅️左燈 ' : (payload.turnSignal > 0 ? '➡️右燈 ' : '');
    const lock = payload.rearAnchored ? ' 🎥鎖尾' : '';
    gyroEl.textContent = `${sig}🧭 ${yaw >= 0 ? '+' : ''}${yaw.toFixed(0)}°${lock}`;
  }
}

function updateSidePerception(vision, target, fsd, sem) {
  const latEl = document.getElementById('spLat');
  const clipTop = document.getElementById('spClipTop');
  const clipTiles = document.getElementById('spClipTiles');
  const vitTop = document.getElementById('spVitTop');
  const vitObjs = document.getElementById('spVitObjs');
  const tgtEl = document.getElementById('spTarget');
  const fsdEl = document.getElementById('spFsdInfo');
  const spSem = document.getElementById('spSemTop');
  if (!clipTop) return;
  if (spSem && sem) {
    if (sem.modelLoaded) {
      spSem.textContent = (sem.summaryZh || '無顯著區域') + (sem.waterAheadHazard ? ' 🌊前方水域!' : '') + ` (${sem.latencyMs || 0}ms)`;
      spSem.style.color = sem.waterAheadHazard ? '#f87171' : '#bae6fd';
    } else {
      spSem.textContent = 'ADE20K 待命';
      spSem.style.color = '#94a3b8';
    }
  }
  if (vision && vision.modelLoaded) {
    latEl.textContent = `CLIP ${vision.latencyMs || 0}ms • ViT ${vision.vitLatencyMs || 0}ms ANE`;
    const topStr = (vision.topClipConcepts || []).join(' · ') || (vision.tileTopLabels || []).slice(0, 3).join(' · ');
    clipTop.textContent = `${topStr}${vision.isSemanticStuck ? ' ⚠️語意卡死' : ''}`;
    clipTiles.textContent = `5切片: ${(vision.tileTopLabels || []).join(' / ') || '-'}`;
  } else {
    clipTop.textContent = '待命（開啟 FSD雷達 或 AI 即啟動）';
    clipTiles.textContent = '5切片: -';
  }
  if (vision && vision.vitModelLoaded) {
    vitTop.textContent = `${vision.vitGlobalLabel || '-'} (${Math.round((vision.vitGlobalConf || 0) * 100)}%)`;
    const objs = (vision.objectTags || []).map(o => `${o.yoloLabel}→${o.vitLabel}(${Math.round((o.vitConf || 0) * 100)}%) [${o.clipLabelZh}]`);
    vitObjs.textContent = objs.length ? `物件細分類: ${objs.join(' | ')}` : `5切片: ${(vision.vitTileLabels || []).join(', ') || '-'}`;
  } else {
    vitTop.textContent = '待命';
    vitObjs.textContent = '物件細分類: -';
  }
  if (target && target.active) {
    tgtEl.textContent = `${target.intentQueryZh} → ${target.targetLabel} • CLIP ${Number(target.clipScore || 0).toFixed(2)} • ${Number(target.distM || 0).toFixed(1)}m [${target.source}]`;
  } else {
    tgtEl.textContent = '未鎖定（視野出現符合意圖物件時自動連線）';
  }
  if (fsd && fsd.available && fsd.lane) {
    const s0 = fsd.s0 || {};
    fsdEl.textContent = `FSD 214×120: 車道${Math.round((fsd.lane.conf || 0) * 100)}%(${Number(fsd.lane.widthM || 3.6).toFixed(1)}m) • 障礙${(fsd.obstacles || []).length} • 最近${Math.min(40, Number(s0.minCorridorDistM || 40)).toFixed(1)}m • ${Number(fsd.cvMs || 0).toFixed(1)}ms`;
  }
}

async function pollFsdHud() {
  if (fsdBusy || document.hidden || videoHidden || !isFsdHudActive()) return;
  fsdBusy = true;
  try {
    const r = await fetch('/api/fsd_hud', { cache: 'no-store' });
    if (r.ok) {
      const data = await r.json();
      if (videoArOn) drawFsdHud(data);
      else drawSideBev(data.fsd, data.intentTarget, data);
      updateSidePerception(data.vision, data.intentTarget, data.fsd, data.semanticScene);
    }
  } catch (_) {
  } finally {
    fsdBusy = false;
  }
}

function syncAiPerceptionButtons() {
  const isVlmTuningLite = !!(lite.vlmTuningActive || lite.mapSearchRunning);
  const bAi = document.getElementById('bAi');
  if (bAi) {
    bAi.textContent = lite.aiRunning
      ? '⏹ 停止 AI'
      : (isVlmTuningLite ? '⚡ AI 中（VLM 調適）' : '▶ 啟動 AI');
    bAi.className = lite.aiRunning ? 'err' : (isVlmTuningLite ? 'on' : 'ok');
  }
  const bPerc = document.getElementById('bPerc');
  if (bPerc) {
    bPerc.textContent = lite.perceptionRunning ? '⏹ 停止感知' : '👁️ 開啟感知';
    bPerc.className = lite.perceptionRunning ? 'err' : 'on';
  }
  const mobPerc = document.getElementById('mobPercBtn');
  if (mobPerc) {
    const showIdlePerc = !lite.perceptionRunning;
    mobPerc.classList.toggle('hidden', !showIdlePerc);
  }
  const mAi = document.getElementById('mobMenuAiBtn');
  if (mAi) {
    mAi.textContent = lite.aiRunning ? '⏹ 停止 AI' : '▶ 啟動 AI';
    mAi.className = lite.aiRunning ? 'err' : 'ok';
  }
  const mPerc = document.getElementById('mobMenuPercBtn');
  if (mPerc) {
    mPerc.textContent = lite.perceptionRunning ? '⏹ 停止感知' : '👁️ 開啟感知';
    mPerc.className = lite.perceptionRunning ? 'err' : 'on';
  }
}

async function togglePerception() {
  const ep = lite.perceptionRunning ? '/api/v3/perception/stop' : '/api/v3/perception/start';
  try {
    const r = await fetch(ep, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
    if (r.ok) {
      const j = await r.json();
      if (typeof j.perceptionRunning === 'boolean') lite.perceptionRunning = j.perceptionRunning;
      if (typeof j.aiRunning === 'boolean') lite.aiRunning = j.aiRunning;
      syncAiPerceptionButtons();
    }
  } catch (_) {}
  pollLite();
}

async function act(action, extra = {}) {
  try {
    const r = await fetch('/api/action', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action, ...extra }) });
    if (r.ok) {
      try {
        const j = await r.json();
        if (typeof j.aiRunning === 'boolean') lite.aiRunning = j.aiRunning;
        if (typeof j.perceptionRunning === 'boolean') lite.perceptionRunning = j.perceptionRunning;
        syncAiPerceptionButtons();
      } catch (_) {}
    }
  } catch (_) {}
  if (action === 'start_ai' || action === 'stop_ai' || action === 'start_perception' || action === 'stop_perception' || action === 'connect' || action === 'disconnect') {
    pollLite();
  }
}

function saveGoals() {
  act('set_goals', {
    longTermGoal: document.getElementById('inLT').value,
    shortTermGoal: document.getElementById('inST').value
  });
}

/* Complete DualSense Controller Binding */
const holdTimers = {};
const stickDrag = { left: { active: false, last: 0 }, right: { active: false, last: 0 } };

function togglePadLock() {
  padUnlocked = !padUnlocked;
  const b = document.getElementById('bLock');
  b.textContent = padUnlocked ? '🔓 完整手把已解鎖（全鍵長按 + 雙搖桿）' : '🔒 手把已鎖定（點此解鎖）';
  b.className = padUnlocked ? 'ok' : '';
  document.getElementById('padArea').classList.toggle('locked', !padUnlocked);
  if (!padUnlocked) releaseAllPad();
}

function releaseAllPad() {
  Object.keys(holdTimers).forEach(k => stopHold(k));
  ['left', 'right'].forEach(side => {
    stickDrag[side].active = false;
    const z = document.getElementById(side === 'left' ? 'stickZoneL' : 'stickZoneR');
    const k = document.getElementById(side === 'left' ? 'stickKnobL' : 'stickKnobR');
    if (z) z.classList.remove('active');
    if (k) k.style.transform = '';
  });
  act('release_all');
}

function startHold(key, el) {
  if (!padUnlocked || !key) return;
  if (el) el.classList.add('holding');
  act('press', { key, duration: 0.45 });
  clearInterval(holdTimers[key]);
  holdTimers[key] = setInterval(() => {
    if (!padUnlocked) { stopHold(key, el); return; }
    act('press', { key, duration: 0.45 });
  }, 220);
}

function stopHold(key, el) {
  if (el) el.classList.remove('holding');
  if (holdTimers[key]) {
    clearInterval(holdTimers[key]);
    delete holdTimers[key];
    act('release', { key });
  }
}

function sendStick(side, x, y, active, force = false) {
  const st = stickDrag[side];
  const now = performance.now();
  if (!force && active && (now - st.last) < 42) return;
  st.last = now;
  act('stick', { stick: side, x: Number(x.toFixed(3)), y: Number(y.toFixed(3)), active });
}

function bindStick(zoneId, knobId, readId, side) {
  const zone = document.getElementById(zoneId), knob = document.getElementById(knobId), read = document.getElementById(readId);
  if (!zone || !knob) return;
  const maxR = 24;
  const move = (e) => {
    const r = zone.getBoundingClientRect();
    let dx = e.clientX - (r.left + r.width / 2), dy = e.clientY - (r.top + r.height / 2);
    const d = Math.hypot(dx, dy);
    if (d > maxR) { dx = dx / d * maxR; dy = dy / d * maxR; }
    knob.style.transform = `translate(${dx.toFixed(1)}px,${dy.toFixed(1)}px)`;
    const nx = Math.max(-1, Math.min(1, dx / maxR)), ny = Math.max(-1, Math.min(1, dy / maxR));
    if (read) read.textContent = fmtPolar(nx, -ny);
    sendStick(side, nx, ny, true);
  };
  zone.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    stickDrag[side].active = true;
    zone.classList.add('active');
    try { zone.setPointerCapture(e.pointerId); } catch (_) {}
    move(e);
  });
  zone.addEventListener('pointermove', (e) => { if (stickDrag[side].active) { e.preventDefault(); move(e); } });
  const end = (e) => {
    if (!stickDrag[side].active) return;
    stickDrag[side].active = false;
    zone.classList.remove('active');
    knob.style.transform = '';
    if (read) read.textContent = '中立';
    sendStick(side, 0, 0, false, true);
    try { zone.releasePointerCapture(e.pointerId); } catch (_) {}
  };
  zone.addEventListener('pointerup', end);
  zone.addEventListener('pointercancel', end);
}

document.querySelectorAll('#padArea button[data-key]').forEach(btn => {
  const k = btn.dataset.key;
  btn.addEventListener('pointerdown', e => { e.preventDefault(); try { btn.setPointerCapture(e.pointerId); } catch (_) {} startHold(k, btn); });
  btn.addEventListener('pointerup', e => { e.preventDefault(); stopHold(k, btn); try { btn.releasePointerCapture(e.pointerId); } catch (_) {} });
  btn.addEventListener('pointercancel', () => stopHold(k, btn));
});
bindStick('stickZoneL', 'stickKnobL', 'stickReadL', 'left');
bindStick('stickZoneR', 'stickKnobR', 'stickReadR', 'right');

function syncLivePad(pad) {
  if (!pad) return;
  const ks = new Set((pad.keys || []).map(x => String(x).toLowerCase()));
  if ((pad.l2 || 0) > 0.05) ks.add('l2');
  if ((pad.r2 || 0) > 0.05) ks.add('r2');
  document.querySelectorAll('#padArea button[data-key]').forEach(btn => {
    const k = btn.dataset.key;
    btn.classList.toggle('live-on', ks.has(k) || (k === 'focus' && ks.has('l3') && ks.has('r3')));
  });
  const maxR = 22;
  if (!stickDrag.left.active) {
    document.getElementById('stickKnobL').style.transform = `translate(${(Number(pad.lx || 0) * maxR).toFixed(1)}px,${(Number(pad.ly || 0) * maxR).toFixed(1)}px)`;
    document.getElementById('stickReadL').textContent = fmtPolar(pad.lx, -Number(pad.ly || 0));
  }
  if (!stickDrag.right.active) {
    document.getElementById('stickKnobR').style.transform = `translate(${(Number(pad.rx || 0) * maxR).toFixed(1)}px,${(Number(pad.ry || 0) * maxR).toFixed(1)}px)`;
    document.getElementById('stickReadR').textContent = fmtPolar(pad.rx, -Number(pad.ry || 0));
  }
}

/* Action Chain Renderer */
function renderActionChain(ac) {
  if (!ac || !ac.steps) return;
  document.getElementById('acMode').textContent = ac.goalModeZh || '🧭 動作鏈';
  const mg = ac.microGoal ? ` ｜ 微目標：${ac.microGoal}` : '';
  document.getElementById('acGoal').textContent = `🎯 ${ac.shortTermGoal || '自由探索'}${mg}`;
  const cur = Math.min((ac.currentStepIndex || 0) + 1, Math.max(1, ac.totalSteps || 1));
  const sp = document.getElementById('acStep');
  sp.textContent = ac.isPreempted ? `⚡ 插隊中 (${cur}/${ac.totalSteps || 1})` : `步進 ${cur}/${ac.totalSteps || 1}`;
  sp.style.color = ac.isPreempted ? '#fb923c' : '#facc15';

  const stepsHtml = (ac.steps || []).map((s, idx) => {
    const icon = s.status === 'preempted' ? '⚡' : (s.status === 'active' ? '▶' : (s.status === 'done' ? '✓' : '○'));
    const box = `<div class="ac-step ${esc(s.status)}" title="${esc(s.intentId)}">
      <div class="ac-step-top"><span>${icon} ${esc(s.titleZh)}</span><span class="ac-step-type">${esc(s.s0Type)}</span></div>
      <div class="ac-step-det">${esc(s.detailZh || s.intentId)}</div>
    </div>`;
    return idx < ac.steps.length - 1 ? `${box}<span class="ac-arrow">→</span>` : box;
  }).join('');
  const sEl = document.getElementById('acSteps');
  if (sEl.dataset.h !== stepsHtml) { sEl.dataset.h = stepsHtml; sEl.innerHTML = stepsHtml; }

  const tmap = { cyan:'#22d3ee', blue:'#60a5fa', orange:'#fb923c', red:'#f87171', purple:'#c084fc', green:'#4ade80', gray:'#64748b' };
  const pipeHtml = (ac.pipelineStages || []).map(st => {
    const c = tmap[st.tint] || '#22d3ee';
    return `<div class="ac-stage ${st.active ? 'on' : ''}" style="--stcol:${c}">
      <div class="ac-st-top"><span class="ac-dot"></span><span>${esc(st.code)} ${esc(st.titleZh)}</span></div>
      <div class="ac-st-val">${esc(st.valueZh)}</div>
    </div>`;
  }).join('');
  const pEl = document.getElementById('acPipe');
  if (pEl.dataset.h !== pipeHtml) { pEl.dataset.h = pipeHtml; pEl.innerHTML = pipeHtml; }

  const fEl = document.getElementById('acFlash');
  const age = (typeof ac.lastTransitionAgeSec === 'number' && ac.lastTransitionAgeSec >= 0) ? ` (${Number(ac.lastTransitionAgeSec).toFixed(1)}s前)` : '';
  const sig = `${ac.lastTransitionSource}|${ac.lastTransitionSummary}|${ac.lastTransitionReason}`;
  const fHtml = `<span class="mono" style="color:var(--orange);font-weight:800;">🔄 最新切換 [${esc(ac.lastTransitionSource || '-')}]${esc(age)}：</span>
    <span class="mono" style="color:#fde047;font-weight:700;">${esc(ac.lastTransitionSummary || '-')}</span>
    ${ac.lastTransitionReason ? `<span style="color:#e2e8f0;">— ${esc(ac.lastTransitionReason)}</span>` : ''}`;
  if (fEl.dataset.h !== fHtml) {
    fEl.dataset.h = fHtml;
    fEl.innerHTML = fHtml;
    if (lastFlashSig && lastFlashSig !== sig) {
      fEl.classList.add('pulse');
      setTimeout(() => fEl.classList.remove('pulse'), 550);
    }
    lastFlashSig = sig;
  }
}

/* Vertical Decision Tree + SVG Wires + 3-Box Inspector */
function selectNode(id) {
  selNodeId = (selNodeId === id) ? null : id;
  renderTreeDOM();
}
function jumpNode(id, ev) {
  if (ev) ev.stopPropagation();
  if (activeOnly && (!lastNodesById[id] || !lastNodesById[id].active)) {
    activeOnly = false;
    document.getElementById('bActOnly').className = '';
  }
  selNodeId = id;
  renderTreeDOM();
  requestAnimationFrame(() => {
    const el = document.querySelector(`.tnode[data-nid="${id}"]`);
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
  });
}

function drawWires() {
  const svg = document.getElementById('gwTreeSvg');
  const vp = document.getElementById('gwTreeVp');
  if (!svg || !vp || wireMode === 'off' || curTab !== 'tree') { if (svg) svg.innerHTML = ''; return; }
  const vr = vp.getBoundingClientRect();
  if (vr.width < 10 || vr.height < 10) return;
  const rects = {};
  vp.querySelectorAll('.tnode[data-nid]').forEach(el => {
    const r = el.getBoundingClientRect();
    rects[el.dataset.nid] = { cx: r.left - vr.left + r.width / 2, top: r.top - vr.top, bot: r.bottom - vr.top };
  });
  const out = [];
  Object.values(lastNodesById).forEach(src => {
    const sr = rects[src.id];
    if (!sr || !src.next) return;
    src.next.forEach(e => {
      const tr = rects[e.to];
      if (!tr) return;
      const isSel = selNodeId && (selNodeId === src.id || selNodeId === e.to);
      const isAct = !!e.active;
      if (wireMode === 'active' && !isAct && !isSel) return;
      const dy = Math.max(18, Math.abs(tr.top - sr.bot) * 0.5);
      const d = `M ${sr.cx.toFixed(1)} ${sr.bot.toFixed(1)} C ${sr.cx.toFixed(1)} ${(sr.bot + dy).toFixed(1)}, ${tr.cx.toFixed(1)} ${(tr.top - dy).toFixed(1)}, ${tr.cx.toFixed(1)} ${tr.top.toFixed(1)}`;
      const col = src.tint || '#22d3ee';
      const op = isSel ? 0.95 : (isAct ? 0.78 : 0.16);
      const sw = isSel ? 2.3 : (isAct ? 1.8 : 1.0);
      if (isAct || isSel) out.push(`<path d="${d}" fill="none" stroke="${col}" stroke-width="${(sw + 2.4).toFixed(1)}" opacity="${(op * 0.22).toFixed(2)}" stroke-linecap="round"/>`);
      out.push(`<path class="wpath ${isAct ? 'active' : ''}" d="${d}" stroke="${col}" stroke-width="${sw}" opacity="${op}"/>`);
      if (isAct || isSel) out.push(`<circle cx="${tr.cx.toFixed(1)}" cy="${tr.top.toFixed(1)}" r="3" fill="${col}" opacity="${op}"/>`);
    });
  });
  svg.setAttribute('viewBox', `0 0 ${Math.round(vr.width)} ${Math.round(vr.height)}`);
  svg.innerHTML = out.join('');
}

async function saveMergedGoal() {
  const g = (document.getElementById('inGoal')?.value || '').trim();
  if (!g) return;
  if (lite.enginePreset === 'local-world-model-v2') {
    await fetch('/api/v3/goal', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ goal: g }) }).catch(() => {});
  } else {
    await act('set_goals', { longTermGoal: g, shortTermGoal: g });
  }
  lastTreeHash = '';
  fetchTabData();
}

function renderTreeDOM() {
  if (!lastTreeData) return;
  const all = lastTreeData.nodes || [];
  lastNodesById = {};
  all.forEach(n => { lastNodesById[n.id] = n; });

  // Render Merged Intent Chain right above the compact Decision Tree
  const mis = document.getElementById('mergedIntentSteps');
  if (lastTreeData.mode === 'v22') {
    const ch = lastTreeData.v22IntentChain || [];
    const curIdx = Number(lastTreeData.v22IntentIndex || 0);
    const acM = document.getElementById('acMode'), acG = document.getElementById('acGoal'), acS = document.getElementById('acStep');
    if (acM) acM.textContent = `🧠 ${lastTreeData.modelVersion || 'V3'} S2 意圖鏈`;
    if (acG) acG.textContent = `🎯 ${lastTreeData.v22Goal || '-'}`;
    const regT = Number(lastTreeData.stageRegressionCount || 0);
    if (acS) acS.textContent = `步進 ${Math.min(curIdx + 1, Math.max(1, ch.length))}/${Math.max(1, ch.length)} • 倒退 ${regT} 次`;
    if (mis) {
      mis.innerHTML = ch.map((n, idx) => {
        const cls = idx < curIdx ? 's2-node done' : (idx === curIdx ? 's2-node active' : 's2-node');
        const ico = idx < curIdx ? '✓ ' : (idx === curIdx ? '▶ ' : '');
        return `${idx > 0 ? '<span style="color:#475569;">→</span>' : ''}<span class="${cls}">${ico}${esc(n.titleZh || n.id)}</span>`;
      }).join('');
    }
    const inG = document.getElementById('inGoal');
    if (inG && !goalsLoaded && lastTreeData.v22Goal) { inG.value = lastTreeData.v22Goal; goalsLoaded = true; }
  }

  // Show State Machine (FSM) only — traditional multi-layer decision tree removed
  const stages = lastTreeData.mode === 'v22'
    ? [
        { id:3, idx:'FSM', name:'狀態機分支與安全仲裁', tint:'#f97316' }
      ]
    : [
        { id:4, idx:'FSM', name:'執行狀態機分支', tint:'#f97316' }
      ];

  let html = '';
  stages.forEach(st => {
    const sAll = all.filter(n => n.stage === st.id);
    if (!sAll.length) return;
    const actCnt = sAll.filter(n => n.active).length;
    const list = activeOnly ? sAll.filter(n => n.active || n.id === selNodeId) : sAll;
    const shown = list.length ? list : sAll.slice(0, 1);
    html += `<div class="dt-stage">
      <div class="dt-shd"><span style="color:${st.tint}">${st.idx} ${st.name}</span><span class="mono" style="color:${actCnt > 0 ? '#4ade80' : '#64748b'};font-size:10px;">${actCnt}/${sAll.length} 亮燈</span></div>
      <div class="dt-grid">`;
    shown.forEach(n => {
      const sel = selNodeId === n.id;
      const hzVal = Number(n.hz || 0);
      const cntVal = Number(n.count || 0);
      const isLit = !!n.active || hzVal > 0;
      html += `<div class="dt-tile ${isLit ? 'on' : ''} ${sel ? 'sel' : ''}" data-nid="${esc(n.id)}" style="--ntint:${n.tint || st.tint}" onclick="selectNode('${esc(n.id)}')">
        <div class="dt-top"><span class="dt-led"></span><span style="color:var(--mut);font-family:ui-monospace,monospace;font-size:9.5px;">${esc(n.code || '')}</span><span>${esc(n.title)}</span></div>
        <div class="dt-metrics">
          <span class="dt-fps">${hzVal > 0 ? hzVal.toFixed(1) + ' FPS' : '0 FPS'}</span>
          <span class="dt-cnt">${cntVal} 次</span>
        </div>
        <div class="dt-st">${esc(n.status || '-')}</div>
      </div>`;
    });
    html += `</div></div>`;
  });
  document.getElementById('treeList').innerHTML = html;

  const insp = document.getElementById('gwInsp');
  const sn = selNodeId ? lastNodesById[selNodeId] : null;
  if (!sn) {
    insp.classList.remove('open');
  } else {
    document.getElementById('gwInspTitle').textContent = `[${sn.code || '-'}] ${sn.title}（${Number(sn.hz||0).toFixed(1)} FPS · ${Number(sn.count||0)} 次）`;
    document.getElementById('gwInspIn').innerHTML = esc(sn.inText || '-').replace(/\n/g, '<br>');
    document.getElementById('gwInspOut').innerHTML = esc(sn.outText || '-').replace(/\n/g, '<br>');
    const nxt = sn.next || [];
    document.getElementById('gwInspNext').innerHTML = nxt.length
      ? nxt.map(e => {
          const tn = lastNodesById[e.to];
          return `<button class="npill ${e.active ? 'on' : ''}" onclick="jumpNode('${esc(e.to)}', event)"><span class="mono" style="color:var(--cyan)">${esc(tn ? tn.code : e.to)}</span>${esc(tn ? tn.title : e.to)} · ${esc(e.cond)}</button>`;
        }).join('')
      : '<span style="color:var(--mut)">終端輸出節點（直接送至 PS5 DualSense）</span>';
    insp.classList.add('open');
  }
}

/* Causal Intent Trace Renderer */
function setItFilter(f) {
  itFilter = f;
  document.getElementById('itFAll').classList.toggle('on', f === 'all');
  document.getElementById('itFMajor').classList.toggle('on', f === 'major');
  document.getElementById('itFS005').classList.toggle('on', f === 's005');
  renderIntentEvents();
}

function renderIntentEvents() {
  if (!lastChainData) return;
  const pathEl = document.getElementById('itPath');
  if (lastChainData.intentTraceLogPath) pathEl.textContent = `📄 JSONL 紀錄檔：${lastChainData.intentTraceLogPath}`;
  const evs = (lastChainData.recentIntentEvents || []).filter(ev => {
    if (itFilter === 'major') return (ev.changedFields || []).some(c => c === 'domain' || c === 'intent' || c === 'branch' || c === 'gate');
    if (itFilter === 's005') return String(ev.triggerSource || '').match(/S005|QTE|Watchdog/);
    return true;
  });
  document.getElementById('itCnt').textContent = `${evs.length} 筆`;
  document.getElementById('itList').innerHTML = evs.map(ev => {
    const s = ev.sensors || {};
    const ch = (ev.changedFields || []);
    const isHB = ev.eventType === 'heartbeat';
    const isS5 = String(ev.triggerSource || '').includes('S005');
    const tags = [];
    if (ch.includes('domain')) tags.push(`<span style="color:#facc15">大類: ${esc(ev.fromDomain)} → ${esc(ev.toDomain)}</span>`);
    if (ch.includes('intent')) tags.push(`<span style="color:#38bdf8">意圖: ${esc(ev.fromIntent)} → ${esc(ev.toIntent)}</span>`);
    if (ch.includes('branch')) tags.push(`<span style="color:#c084fc">分支: ${esc(ev.fromBranch)} → ${esc(ev.toBranch)}</span>`);
    if (ch.includes('action')) tags.push(`<span style="color:#4ade80">動作: ${esc(ev.fromAction)} → ${esc(ev.toAction)}</span>`);
    if (ch.includes('gate')) tags.push(`<span style="color:#fb7185">閘: ${esc(ev.fromGate)} → ${esc(ev.toGate)}</span>`);
    const head = tags.length ? tags.join(' · ') : `<span style="color:var(--mut)">心跳維持：${esc(ev.toDomain)} / ${esc(ev.toIntent)}</span>`;
    return `<div class="it-card ${isHB ? 'hb' : (isS5 ? 's005' : '')}">
      <div style="display:flex;justify-content:space-between;gap:6px;flex-wrap:wrap;margin-bottom:3px;">
        <span class="mono" style="color:var(--cyan);font-weight:700;">#${ev.id} t=${Number(ev.elapsedSec || 0).toFixed(1)}s (${esc(ev.timestamp)})</span>
        <span class="pill" style="padding:1px 7px;font-size:10px;color:#fbbf24;">${esc(ev.triggerSource)}${ch.length ? ' · ' + esc(ch.join(',')) : ''}</span>
      </div>
      <div class="mono" style="margin-bottom:3px;">${head}</div>
      <div style="color:#e2e8f0;margin-bottom:3px;">💡 <b>原因：</b>${esc(ev.reasonZh)}</div>
      <div class="mono" style="font-size:10px;color:var(--mut);">📊 Depth=${s.depthL}/${s.depthC}/${s.depthR}% · ★=${s.wantedStars}(${esc(s.starState)}) · Heat=${esc(s.heatFlags)} · TX: ${esc(s.txSummary)}</div>
    </div>`;
  }).join('') || '<div class="mono" style="color:var(--mut);padding:8px;">尚無意圖切換紀錄（啟動 AI 後即時更新）</div>';
}

async function pollLite() {
  if (document.hidden) return;
  try {
    const r = await fetch('/api/lite', { cache: 'no-store' });
    lite = await r.json();
    document.getElementById('pConn').textContent = lite.connected ? '🟢 已連線' : (lite.connecting ? '🟡 連線中' : '⚪ 未連線');
    document.getElementById('pFps').textContent = `${lite.videoFPS} FPS • AI ${lite.aiFPS}`;
    const mobDot = document.getElementById('mobConnDot');
    if (mobDot) mobDot.className = 'mob-dot' + (lite.connected ? ' live' : (lite.connecting ? ' wait' : ''));
    const mobFps = document.getElementById('mobFps');
    if (mobFps) mobFps.textContent = `${lite.videoFPS || 0} FPS`;
    const mobConn = document.getElementById('mobMenuConnBtn');
    if (mobConn) {
      mobConn.textContent = lite.connected ? '斷線' : '⚡ 連線';
      mobConn.className = lite.connected ? '' : 'ok';
    }
    const isVlmTuningLite = !!(lite.vlmTuningActive || lite.mapSearchRunning);
    document.getElementById('pBranch').textContent = isVlmTuningLite
      ? (lite.mapSearchRunning ? '⚡ 啟動 AI 中（VLM 調適／地圖搜尋）' : '⚡ 啟動 AI 中（VLM 調適中）')
      : (lite.branch || '待命');
    const hpStr = (typeof lite.hpBars === 'number' && lite.hpBars >= 0) ? `HP ${lite.hpBars}/${lite.hpMaxBars}格` : `HP ${lite.hp >= 0 ? lite.hp + '%' : '滿血'}`;
    document.getElementById('pHud').textContent = `${hpStr} • ★${lite.wanted}`;
    document.getElementById('pTx').textContent = '輸出：' + (lite.txSummary || '-');
    document.getElementById('bConn').textContent = lite.connected ? '斷線' : '⚡ 連線';
    document.getElementById('bConn').className = lite.connected ? '' : 'ok';
    syncAiPerceptionButtons();
    if (!goalsLoaded && lite.enginePreset !== 'local-world-model-v2' && (lite.shortTermGoal || lite.longTermGoal)) {
      const inG = document.getElementById('inGoal');
      if (inG) { inG.value = lite.shortTermGoal || lite.longTermGoal || ''; goalsLoaded = true; }
    }
    if (lite.enginePreset !== 'local-world-model-v2') renderActionChain(lite.actionChain);
    syncLivePad(lite.pad);
    renderXpuLiveStrip(lastXpuData);
    syncVideo();
    syncModelsPoll();
    updateFsdButton();
    if (lite.enginePreset !== 'local-world-model-v2' && !isFsdHudActive()) updateSidePerception(lite.vision, lite.intentTarget, null);
  } catch (_) {}
}

async function loadWebFsmOverrides() {
  try {
    const r = await fetch('/api/v3/fsm/overrides', { cache: 'no-store' });
    if (!r.ok) return;
    const j = await r.json();
    webFsmOverrides = (j && j.overrides && typeof j.overrides === 'object') ? j.overrides : j;
    syncTakeoverButtonsUI();
  } catch (_) {}
}

function syncTakeoverButtonsUI() {
  const np = (webFsmOverrides && webFsmOverrides.nodeParams) || {};
  const drv = np.opt_a_toggle_shield || np.opt_a_driving_shield || {};
  const actTh = Number(drv.takeoverActConf ?? 1.01);
  const oodTh = Number(drv.takeoverOodConf ?? 1.01);
  const is100 = actTh >= 1.005 || oodTh >= 1.005;
  const is0 = actTh <= 0.005 && oodTh <= 0.005;
  const is80 = !is100 && !is0;

  const b100 = document.getElementById('btnSfPreset100');
  const b80 = document.getElementById('btnSfPreset80');
  const b0 = document.getElementById('btnSfPreset0');
  const badge = document.getElementById('sfTakeoverBadge');
  if (b100) b100.classList.toggle('on', is100);
  if (b80) b80.classList.toggle('on', is80);
  if (b0) b0.classList.toggle('on', is0);
  if (badge) {
    badge.textContent = is100
      ? '🤖 100% SF 接管 (V3.3 僅感知)'
      : (is0 ? '🧠 純神經網路 (0.00)' : `⚖️ 低信心接管 (<${actTh.toFixed(2)})`);
  }
}

async function applyWebTakeoverPreset(mode) {
  if (!webFsmOverrides || typeof webFsmOverrides !== 'object') {
    await loadWebFsmOverrides();
  }
  const base = (webFsmOverrides && typeof webFsmOverrides === 'object')
    ? JSON.parse(JSON.stringify(webFsmOverrides))
    : { version: 1, nodeParams: {}, stageMasks: {}, customConditions: [] };
  if (!base.nodeParams) base.nodeParams = {};
  for (const sk of ['opt_a_toggle_shield', 'opt_a_driving_shield']) {
    if (!base.nodeParams[sk]) base.nodeParams[sk] = {};
    if (mode === 'sf100') {
      base.nodeParams[sk].takeoverActConf = 1.01;
      base.nodeParams[sk].takeoverOodConf = 1.01;
    } else if (mode === 'purenn') {
      base.nodeParams[sk].takeoverActConf = 0.00;
      base.nodeParams[sk].takeoverOodConf = 0.00;
    } else {
      base.nodeParams[sk].takeoverActConf = 0.80;
      base.nodeParams[sk].takeoverOodConf = 0.78;
    }
  }
  try {
    const r = await fetch('/api/v3/fsm/overrides', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(base)
    });
    const j = await r.json().catch(() => ({}));
    if (r.ok && j.ok !== false) {
      webFsmOverrides = (j && j.overrides) ? j.overrides : base;
      syncTakeoverButtonsUI();
    }
  } catch (_) {}
}

function renderTab1SfCockpit(d) {
  if (!d) return;
  const mf = d.minimalFSM || {};
  const pHfsm = document.getElementById('pHfsm');
  const pLoop = document.getElementById('pLoopAlert');
  if (pHfsm) {
    const h = mf.hfsm;
    if (mf.active && h && h.code) {
      const codeStr = (String(h.code) === '5c') ? '5c-0' : String(h.code);
      const isInt = (Number(h.phase) === 0) || codeStr.toUpperCase().startsWith('INT-');
      const tr = String(h.transition || '');
      const arrow = isInt ? '⚡ ' : (tr === 'retreat' ? '↩ ' : (tr === 'advance' ? '↗ ' : '● '));
      const retTo = String(h.returnTo || mf.hfsmReturnTo || '');
      const retSuffix = retTo ? ` →返${retTo}` : '';
      pHfsm.textContent = `${arrow}${codeStr} ${h.label || ''}${retSuffix}`.trim();
      pHfsm.style.display = 'inline-flex';
      pHfsm.style.borderColor = isInt ? '#f87171' : (tr === 'retreat' ? '#fb923c' : '#2dd4bf');
      pHfsm.style.background = isInt ? '#450a0a' : (tr === 'retreat' ? '#431407' : '#052e2b');
      pHfsm.style.color = isInt ? '#fecaca' : (tr === 'retreat' ? '#fed7aa' : '#5eead4');
    } else {
      pHfsm.style.display = 'none';
    }
  }
  if (pLoop) {
    const la = (mf.hfsm && mf.hfsm.loopAlert) || mf.hfsmLoopAlert || null;
    if (mf.active && la && la.active) {
      const pat = String(la.pattern || 'LOOP');
      const cnt = Number(la.count || 0);
      pLoop.textContent = cnt > 0 ? `🔴 LOOP ${pat} ×${cnt}` : `🔴 LOOP ${pat}`;
      pLoop.style.display = 'inline-flex';
    } else {
      pLoop.style.display = 'none';
    }
  }
  const gf = mf.guardFlags || {};
  const counts = (mf.callCounts && typeof mf.callCounts === 'object') ? mf.callCounts : {};
  const transitions = Array.isArray(mf.recentTransitions) ? mf.recentTransitions : [];
  let stack = Array.isArray(mf.activeCallStack) ? mf.activeCallStack.slice() : [];
  if (!stack.length && mf.active && mf.entrySkill) stack = [mf.entrySkill];

  // 1. Active Call Stack breadcrumb with ↺ LOOP & ×N counts
  const stackEl = document.getElementById('sfStackRow');
  if (stackEl) {
    let sHtml = '';
    if (stack.length) {
      sHtml = stack.map((sk, idx) => {
        const isLeaf = idx === stack.length - 1;
        const loopSym = WEB_LOOPING_SFS.has(sk) ? ' ↺' : '';
        const cnt = Number(counts[sk] || 0);
        const cntTxt = cnt > 0 ? `<span style="opacity:.85;font-size:9.5px;">×${cnt}</span>` : '';
        return `${idx > 0 ? '<span class="mono" style="color:#38bdf8;font-weight:900;">──►</span>' : ''}`
          + `<span class="sf-stack-chip ${isLeaf ? 'leaf' : ''}">${esc(sk)}${loopSym}${cntTxt}</span>`;
      }).join('');
      if (mf.lastTag) {
        sHtml += `<span class="pill mono" style="margin-left:auto;padding:1px 7px;font-size:10px;background:#0c4a6e;color:#e0f2fe;" title="${esc(mf.lastTag)}">${esc(webFriendlyTagZh(mf.lastTag))}</span>`;
      }
    } else {
      sHtml = `<span class="mono" style="color:#94a3b8;font-size:10.5px;">⚪ Minimal FSM 待機 (${esc(mf.entrySkill || 'main_loop')}) · 點「▶ 開始 AI」自動啟動 main_loop ↺</span>`;
    }
    if (stackEl.dataset.h !== sHtml) { stackEl.dataset.h = sHtml; stackEl.innerHTML = sHtml; }
  }

  // 2. K6 Stage Action Mask live allowed keys
  const k6El = document.getElementById('sfK6Row');
  if (k6El) {
    const stName = String(gf.actionMaskStage || (d.s1State === 'in_vehicle' ? 'driving' : 'on_foot'));
    const ovMasks = (webFsmOverrides && webFsmOverrides.stageMasks) || {};
    const ovSpec = ovMasks[stName];
    const fbSpec = WEB_K6_STAGE_MASKS[stName] || { allowAxes: [], allowButtons: [] };
    const allowList = ovSpec
      ? [...(ovSpec.allowAxes || []).map(a => String(a).toUpperCase()), ...(ovSpec.allowButtons || [])]
      : [...fbSpec.allowAxes, ...fbSpec.allowButtons];
    const blockedCnt = Number(gf.actionMaskBlockedCount || 0);
    const pillsHtml = allowList.length
      ? allowList.map(k => `<span class="sf-k6-pill">✓ ${esc(k)}</span>`).join('')
      : '<span class="mono" style="color:#94a3b8;font-size:10px;">(全屏蔽/中立)</span>';
    const k6Html = `<span class="mono" style="color:#22d3ee;font-weight:900;font-size:10.5px;">🛡️ K6 [${esc(stName)}]：</span>`
      + pillsHtml
      + `<span class="mono" style="margin-left:auto;font-size:10px;color:${blockedCnt > 0 ? '#fbbf24' : '#64748b'};">攔截 ${blockedCnt}</span>`;
    if (k6El.dataset.h !== k6Html) { k6El.dataset.h = k6Html; k6El.innerHTML = k6Html; }
  }

  // 2B. Live `cv.match` Pure-CPU Visual Feature Hit Card
  const cmRow = document.getElementById('sfCvMatchRow');
  const cmTxt = document.getElementById('sfCvMatchText');
  const cmBdg = document.getElementById('sfCvMatchBadge');
  if (cmRow && cmTxt && cmBdg) {
    const lm = mf.lastMatch || {};
    const sc = Math.max(0, Math.min(1, Number(lm.score || 0)));
    const hasProbe = sc > 0.001;
    const isHit = hasProbe && (lm.matched === true || sc >= 0.65);
    cmRow.classList.toggle('hit', isHit);
    cmBdg.classList.toggle('hit', isHit);
    if (hasProbe) {
      const pct = Math.round(sc * 100);
      const ncc = Number(lm.patchNCC || 0).toFixed(2);
      const ms = Number(lm.computeMs || 0).toFixed(2);
      const px = Number(lm.peakX || 0).toFixed(2);
      const py = Number(lm.peakY || 0).toFixed(2);
      cmTxt.textContent = `👁️ 視覺特徵匹配: score ${pct}% (NCC ${ncc}, 峰值 ${px},${py}, 耗時 ${ms}ms)`;
      cmTxt.style.color = isHit ? '#86efac' : '#e2e8f0';
      cmBdg.textContent = isHit ? `🟢 命中 ${pct}%` : `⚪ 未達門檻 ${pct}%`;
    } else {
      cmTxt.textContent = '👁️ 視覺特徵匹配 (cv.match): 待命（0% OCR 純 CPU 特徵引擎就緒）';
      cmTxt.style.color = '#94a3b8';
      cmBdg.textContent = '⚪ 待命';
    }
  }

  // 3. Latest CALL / RETURN / LOOP transition event
  const trEl = document.getElementById('sfTransMini');
  if (trEl) {
    if (transitions.length) {
      const lastTr = transitions[transitions.length - 1];
      const tp = String(lastTr.type || 'call').toLowerCase();
      const sym = tp === 'return' ? '◄── RETURN' : (tp === 'loop' ? '↺ LOOP' : 'CALL ──►');
      const col = tp === 'return' ? '#34d399' : (tp === 'loop' ? '#c084fc' : '#38bdf8');
      const rsn = lastTr.reason ? ` {${esc(lastTr.reason)}}` : '';
      const trHtml = `<span style="color:${col};font-weight:800;">${sym}</span>`
        + `<span>${esc(lastTr.from || '')} → ${esc(lastTr.to || '')}${rsn}</span>`
        + `<span style="margin-left:auto;color:#64748b;">step #${esc(lastTr.step ?? mf.stepCount ?? 0)}</span>`;
      if (trEl.dataset.h !== trHtml) { trEl.dataset.h = trHtml; trEl.innerHTML = trHtml; }
    }
  }

  // 4. 9-Bin 3-in-1 Driving Corridor Bar (corridorDepth9 + corridorRoad9 + minimapNavSteer)
  const depth9 = Array.isArray(d.corridorDepth9) && d.corridorDepth9.length === 9
    ? d.corridorDepth9
    : [0.8, 0.8, 0.8, 0.85, 0.85, 0.85, 0.8, 0.8, 0.8];
  const road9 = Array.isArray(d.corridorRoad9) && d.corridorRoad9.length === 9
    ? d.corridorRoad9
    : [0.3, 0.45, 0.6, 0.75, 0.8, 0.75, 0.6, 0.45, 0.3];
  const np = (webFsmOverrides && webFsmOverrides.nodeParams && webFsmOverrides.nodeParams.opt_a_toggle_shield) || {};
  const minClr = Number(np.minBinClearance ?? 0.35);

  const thrEl = document.getElementById('sfCorrThr');
  if (thrEl) thrEl.style.bottom = `${Math.max(4, Math.min(95, minClr * 100)).toFixed(1)}%`;

  const gpsInfo = webComputeGpsAndSync(d);
  const pinEl = document.getElementById('sfCorrGpsPin');
  if (pinEl) {
    const pct = gpsInfo.hasAnyGps ? Math.max(6, Math.min(94, (gpsInfo.navSteer + 1) * 50)) : 50;
    pinEl.style.left = `${pct.toFixed(1)}%`;
    pinEl.style.color = gpsInfo.gpsColor;
    pinEl.textContent = gpsInfo.gpsPinZh;
  }
  const syncPillEl = document.getElementById('sfCorrSyncPill');
  if (syncPillEl) {
    syncPillEl.textContent = gpsInfo.syncPillZh;
    syncPillEl.style.color = gpsInfo.syncColor;
    syncPillEl.style.borderColor = gpsInfo.syncBorder;
  }

  const metaEl = document.getElementById('sfCorrMeta');
  if (metaEl) {
    const rFrac = Math.round(Number(d.roadFrac || 0) * 100);
    const rCx = Number(d.roadCenterX || 0);
    metaEl.textContent = `路面 ${rFrac}% • 路心 ${rCx >= 0 ? '+' : ''}${rCx.toFixed(2)}`;
  }

  const binsEl = document.getElementById('sfCorrBins');
  if (binsEl) {
    const colsHtml = `<div class="corr9-thr" id="sfCorrThr" style="bottom:${Math.max(4, Math.min(95, minClr * 100)).toFixed(1)}%;"></div>`
      + depth9.map((dv, idx) => {
          const dClamped = Math.max(0, Math.min(1, Number(dv) || 0));
          const rClamped = Math.max(0, Math.min(1, Number(road9[idx]) || 0));
          const dCol = dClamped >= minClr ? '#34d399' : '#f87171';
          return `<div class="corr9-col" title="Bin ${idx + 1}/9: 深度=${dClamped.toFixed(2)} / 道路=${rClamped.toFixed(2)}">`
            + `<div class="corr9-d" style="height:${(dClamped * 100).toFixed(0)}%;background:${dCol};"></div>`
            + `<div class="corr9-r" style="height:${(rClamped * 100).toFixed(0)}%;"></div>`
            + `</div>`;
        }).join('');
    if (binsEl.dataset.h !== colsHtml) { binsEl.dataset.h = colsHtml; binsEl.innerHTML = colsHtml; }
  }
}

/* ---------- Tab 2: Container-Responsive 3-Mode Live Vector SF/GF Call Graph (ResizeObserver + panX/panY + LOOP/CALL/RETURN) ---------- */
const WCG_LAYOUT = {};
let wcgCurrentLayout = {
  mode: 'adaptive',
  containerW: 1100,
  containerH: 720,
  layoutW: 1100,
  layoutH: 1060,
  maxCols: 4,
  nodes: WCG_LAYOUT,
  legendBox: { x: 24, y: 10, w: 1052, h: 32, items: [] },
  slot2Box: { x: 24, y: 126, w: 1052, h: 640, title: '' },
  slot1Box: { x: 24, y: 836, w: 1052, h: 150, title: '' },
  bus: { x: 550, top: 766, bot: 830, pillW: 480, text: '' },
  tierHeaders: [],
  spineConnectors: [],
  idleShelfBox: null,
  focusHiddenNodes: new Set()
};

const wcgState = {
  layoutMode: 'adaptive',
  panX: 0,
  panY: 0,
  zoom: 1,
  zoomMode: 'fit',
  initializedFit: false,
  lastLayoutW: 0,
  lastFocusSig: '',
  dragging: false,
  suppressBgClick: false,
  dragSession: { active: false, moved: false, startX: 0, startY: 0, startPanX: 0, startPanY: 0 }
};

function wcgClamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function wcgSplitBalancedRows(items, maxCols) {
  if (!items || !items.length) return [];
  const cap = Math.max(1, maxCols);
  if (items.length <= cap) return [items.slice()];
  const numRows = Math.ceil(items.length / cap);
  const base = Math.floor(items.length / numRows);
  const rem = items.length % numRows;
  const rows = [];
  let idx = 0;
  for (let r = 0; r < numRows; r++) {
    const cnt = base + (r < rem ? 1 : 0);
    rows.push(items.slice(idx, idx + cnt));
    idx += cnt;
  }
  return rows;
}

function wcgApplyTransform() {
  const vp = document.getElementById('wcgViewport');
  if (vp) {
    vp.setAttribute('transform', `translate(${wcgState.panX.toFixed(1)},${wcgState.panY.toFixed(1)}) scale(${wcgState.zoom.toFixed(4)})`);
  }
}

function wcgFitToContainer() {
  const wrap = document.getElementById('webCgSvgWrap');
  const rect = wrap ? wrap.getBoundingClientRect() : { width: 1100, height: 720 };
  if (rect.width < 80 || rect.height < 80) return;
  const cw = rect.width, ch = rect.height;
  const padX = 14, padY = 14;
  const availW = Math.max(220, cw - padX * 2);
  const availH = Math.max(180, ch - padY * 2);
  const lw = Math.max(320, wcgCurrentLayout.layoutW);
  const lh = Math.max(320, wcgCurrentLayout.layoutH);
  const fitZoom = wcgClamp(Math.min(availW / lw, availH / lh), 0.12, 1.35);
  wcgState.zoom = fitZoom;
  wcgState.panX = Math.round((cw - lw * fitZoom) / 2);
  wcgState.panY = Math.round((ch - lh * fitZoom) / 2);
  wcgState.zoomMode = 'fit';
  wcgState.initializedFit = true;
  document.querySelectorAll('.wcg-zbtn[data-wz]').forEach(b => b.classList.toggle('on', b.dataset.wz === 'fit'));
  wcgApplyTransform();
}

function wcgSetLayoutMode(mode) {
  if (!['adaptive', 'spine', 'focus'].includes(mode)) return;
  wcgState.layoutMode = mode;
  document.querySelectorAll('.wcg-lbtn[data-wlayout]').forEach(b => b.classList.toggle('on', b.dataset.wlayout === mode));
  if (lastFsmLampsData) {
    renderWebCallGraphSVG(lastFsmLampsData);
    wcgFitToContainer();
  }
}

function wcgSetZoom(mode) {
  if (mode === 'fit') {
    wcgFitToContainer();
    return;
  }
  const wrap = document.getElementById('webCgSvgWrap');
  const rect = wrap ? wrap.getBoundingClientRect() : { width: 1100, height: 720 };
  const cw = Math.max(320, rect.width || 1100), ch = Math.max(260, rect.height || 720);
  const pct = Number(mode) || 100;
  const nextZoom = wcgClamp(pct / 100, 0.12, 2.65);
  let fx = wcgCurrentLayout.layoutW / 2, fy = wcgCurrentLayout.layoutH * 0.38;
  if (webSelectedCgNodeId && WCG_LAYOUT[webSelectedCgNodeId]) {
    const p = WCG_LAYOUT[webSelectedCgNodeId];
    fx = p.x + p.w / 2; fy = p.y + p.h / 2;
  } else if (lastFsmLampsData && lastFsmLampsData.minimalFSM && Array.isArray(lastFsmLampsData.minimalFSM.activeCallStack) && lastFsmLampsData.minimalFSM.activeCallStack.length) {
    const leaf = lastFsmLampsData.minimalFSM.activeCallStack[lastFsmLampsData.minimalFSM.activeCallStack.length - 1];
    if (WCG_LAYOUT[leaf]) { fx = WCG_LAYOUT[leaf].x + WCG_LAYOUT[leaf].w / 2; fy = WCG_LAYOUT[leaf].y + WCG_LAYOUT[leaf].h / 2; }
  }
  wcgState.zoom = nextZoom;
  wcgState.panX = Math.round(cw / 2 - fx * nextZoom);
  wcgState.panY = (pct === 100 && !webSelectedCgNodeId) ? 14 : Math.round(ch / 2 - fy * nextZoom);
  wcgState.zoomMode = String(pct);
  document.querySelectorAll('.wcg-zbtn[data-wz]').forEach(b => b.classList.toggle('on', b.dataset.wz === String(pct)));
  wcgApplyTransform();
}

function wcgZoomAround(factor, clientX, clientY) {
  const wrap = document.getElementById('webCgSvgWrap');
  const rect = wrap ? wrap.getBoundingClientRect() : { left: 0, top: 0, width: 1100, height: 720 };
  const mx = (typeof clientX === 'number') ? (clientX - rect.left) : (rect.width / 2);
  const my = (typeof clientY === 'number') ? (clientY - rect.top) : (rect.height / 2);
  const wx = (mx - wcgState.panX) / wcgState.zoom;
  const wy = (my - wcgState.panY) / wcgState.zoom;
  const nz = wcgClamp(wcgState.zoom * factor, 0.12, 2.65);
  wcgState.panX = mx - wx * nz;
  wcgState.panY = my - wy * nz;
  wcgState.zoom = nz;
  wcgState.zoomMode = 'free';
  document.querySelectorAll('.wcg-zbtn[data-wz]').forEach(b => b.classList.remove('on'));
  wcgApplyTransform();
}

function wcgZoomBy(factor) {
  wcgZoomAround(factor);
}

function toggleWebCgFullscreen() {
  const sec = document.getElementById('webCgSection');
  const btn = document.getElementById('btnWebCgFullscreen');
  if (!sec) return;
  const isFs = sec.classList.toggle('fullscreen-overlay');
  if (btn) btn.textContent = isFs ? '✕ 退出全螢幕 (ESC)' : '⛶ 全螢幕放大 Call Graph';
  requestAnimationFrame(() => {
    if (lastFsmLampsData) renderWebCallGraphSVG(lastFsmLampsData);
    if (wcgState.zoomMode === 'fit') wcgFitToContainer();
  });
}

(function bindWebCgPanZoomAndResize() {
  const wrap = document.getElementById('webCgSvgWrap');
  if (!wrap) return;
  const DRAG_THRESHOLD_PX = 4;

  wrap.addEventListener('wheel', (ev) => {
    ev.preventDefault();
    wcgZoomAround(ev.deltaY > 0 ? 0.90 : 1.11, ev.clientX, ev.clientY);
  }, { passive: false });

  wrap.addEventListener('mousedown', (ev) => {
    if (ev.button !== 0 || ev.target.closest('.wcg-node')) return;
    wcgState.dragSession = {
      active: true,
      moved: false,
      startX: ev.clientX,
      startY: ev.clientY,
      startPanX: wcgState.panX,
      startPanY: wcgState.panY
    };
  });

  window.addEventListener('mousemove', (ev) => {
    if (!wcgState.dragSession.active) return;
    const dx = ev.clientX - wcgState.dragSession.startX;
    const dy = ev.clientY - wcgState.dragSession.startY;
    if (!wcgState.dragSession.moved && Math.hypot(dx, dy) < DRAG_THRESHOLD_PX) return;
    wcgState.dragSession.moved = true;
    wcgState.dragging = true;
    wrap.classList.add('dragging');
    wcgState.panX = wcgState.dragSession.startPanX + dx;
    wcgState.panY = wcgState.dragSession.startPanY + dy;
    wcgState.zoomMode = 'free';
    document.querySelectorAll('.wcg-zbtn[data-wz]').forEach(b => b.classList.remove('on'));
    wcgApplyTransform();
  });

  window.addEventListener('mouseup', () => {
    if (!wcgState.dragSession.active) return;
    if (wcgState.dragSession.moved) {
      wcgState.suppressBgClick = true;
      setTimeout(() => { wcgState.suppressBgClick = false; }, 60);
    }
    wcgState.dragSession.active = false;
    wcgState.dragging = false;
    wrap.classList.remove('dragging');
  });

  wrap.addEventListener('touchstart', (ev) => {
    if (ev.touches.length !== 1 || ev.target.closest('.wcg-node')) return;
    const t = ev.touches[0];
    wcgState.dragSession = {
      active: true,
      moved: false,
      startX: t.clientX,
      startY: t.clientY,
      startPanX: wcgState.panX,
      startPanY: wcgState.panY
    };
  }, { passive: true });

  wrap.addEventListener('touchmove', (ev) => {
    if (!wcgState.dragSession.active || ev.touches.length !== 1) return;
    const t = ev.touches[0];
    const dx = t.clientX - wcgState.dragSession.startX;
    const dy = t.clientY - wcgState.dragSession.startY;
    if (!wcgState.dragSession.moved && Math.hypot(dx, dy) < DRAG_THRESHOLD_PX) return;
    ev.preventDefault();
    wcgState.dragSession.moved = true;
    wcgState.panX = wcgState.dragSession.startPanX + dx;
    wcgState.panY = wcgState.dragSession.startPanY + dy;
    wcgState.zoomMode = 'free';
    document.querySelectorAll('.wcg-zbtn[data-wz]').forEach(b => b.classList.remove('on'));
    wcgApplyTransform();
  }, { passive: false });

  wrap.addEventListener('touchend', () => {
    wcgState.dragSession.active = false;
    wcgState.dragging = false;
    wrap.classList.remove('dragging');
  });

  wrap.addEventListener('click', (ev) => {
    if (wcgState.suppressBgClick) {
      wcgState.suppressBgClick = false;
      return;
    }
    if (ev.target.closest('.wcg-node')) return;
    if (webSelectedCgNodeId) {
      webSelectedCgNodeId = null;
      if (lastFsmLampsData) renderWebCallGraphSVG(lastFsmLampsData);
    }
  });

  wrap.addEventListener('dblclick', (ev) => {
    if (ev.target.closest('.wcg-node')) return;
    ev.preventDefault();
    wcgFitToContainer();
  });

  let lastW = 0, lastH = 0, rafId = 0;
  const onResize = (w, h) => {
    if (w < 80 || h < 80) return;
    const wChanged = Math.abs(w - lastW) >= 4;
    const hChanged = Math.abs(h - lastH) >= 4;
    if (!wChanged && !hChanged) return;
    lastW = w; lastH = h;
    if (wChanged && lastFsmLampsData) renderWebCallGraphSVG(lastFsmLampsData);
    if (wcgState.zoomMode === 'fit' || !wcgState.initializedFit) wcgFitToContainer();
    else wcgApplyTransform();
  };
  if (typeof ResizeObserver !== 'undefined') {
    const ro = new ResizeObserver(entries => {
      for (const entry of entries) {
        const cr = entry.contentRect;
        if (rafId) cancelAnimationFrame(rafId);
        rafId = requestAnimationFrame(() => onResize(Math.round(cr.width), Math.round(cr.height)));
      }
    });
    ro.observe(wrap);
  } else {
    window.addEventListener('resize', () => {
      const r = wrap.getBoundingClientRect();
      onResize(Math.round(r.width), Math.round(r.height));
    });
  }

  window.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') {
      const sec = document.getElementById('webCgSection');
      if (sec && sec.classList.contains('fullscreen-overlay')) toggleWebCgFullscreen();
    }
  });
})();

function wcgCubic(p0, p1, p2, p3, t) {
  const m = 1 - t;
  return m * m * m * p0 + 3 * m * m * t * p1 + 3 * m * t * t * p2 + t * t * t * p3;
}

function wcgResolveFocusStack(nodes, edges, cg, mf) {
  const sfSet = new Set(nodes.filter(n => n.kind === 'sf').map(n => n.id));
  const hasMain = sfSet.has('main_loop');
  const rawStack = Array.isArray(cg.activeCallStack) ? cg.activeCallStack.filter(id => sfSet.has(id)) : [];
  if (mf.active && rawStack.length > 0) return rawStack;
  if (mf.entrySkill && sfSet.has(mf.entrySkill)) {
    if (mf.entrySkill === 'main_loop' && sfSet.has('steal_and_sell_car')) return ['main_loop', 'steal_and_sell_car'];
    return [mf.entrySkill];
  }
  if (webSelectedCgNodeId && sfSet.has(webSelectedCgNodeId)) {
    const target = webSelectedCgNodeId;
    const root = hasMain ? 'main_loop' : 'steal_and_sell_car';
    if (target === root) return [root];
    const adj = {};
    edges.forEach(e => { if (e && e.type === 'call') (adj[e.from] = adj[e.from] || []).push(e.to); });
    const q = [[root]], seen = new Set([root]);
    while (q.length) {
      const p = q.shift(), cur = p[p.length - 1];
      if (cur === target) return p;
      (adj[cur] || []).forEach(nxt => { if (!seen.has(nxt)) { seen.add(nxt); q.push(p.concat(nxt)); } });
    }
    return [root, target];
  }
  return hasMain ? ['main_loop', 'steal_and_sell_car'] : ['steal_and_sell_car'];
}

function wcgBuildLegend(boxX, boxW) {
  const rawItems = [
    ['━━► CALL (yield* ctx.call)', '#38bdf8'],
    ['┈┈► RETURN ({reason})', '#34d399'],
    ['↺ LOOP (自循環+計數)', '#c084fc'],
    ['╍╍► GF K3 Feedback', '#fbbf24'],
    ['🛡️ GF 60Hz (K2–K6)', '#22d3ee']
  ];
  const perRow = boxW >= 980 ? 5 : (boxW >= 560 ? 3 : 2);
  const rows = wcgSplitBalancedRows(rawItems, perRow);
  const rowH = 20, h = 12 + rows.length * rowH, items = [];
  rows.forEach((rItems, rIdx) => {
    const colW = (boxW - 28) / rItems.length;
    rItems.forEach(([txt, col], cIdx) => {
      items.push({ x: Math.round(boxX + 16 + cIdx * colW), y: 10 + 18 + rIdx * rowH, text: txt, color: col });
    });
  });
  return { x: boxX, y: 10, w: boxW, h, items };
}

function wcgComputeLayout(rawW, rawH, mode, nodes, edges, cg, mf) {
  const containerW = Math.max(380, Math.round(rawW || 1100));
  const containerH = Math.max(360, Math.round(rawH || 720));

  // Strict zero-overlap geometry guarantees (minH >= 28px, minV >= 56px, expand pannable canvas instead of squishing!)
  const H_GAP = 36;
  const V_GAP_ROW = 68;
  const V_GAP_TIER = 108;
  const CARD_MIN_W = 228;
  const CARD_MAX_W = 286;
  const CARD_H = 88;
  const IO_H = 78;
  const IDLE_H = 58;
  const OUTER_PAD = 24;
  const INNER_PAD = 20;

  const sfNodes = nodes.filter(n => n.kind === 'sf');
  const sfById = Object.fromEntries(sfNodes.map(n => [n.id, n]));
  const gfNodes = nodes.filter(n => n.kind === 'gf');
  const hasMain = Boolean(sfById.main_loop);

  const leftGutter = mode === 'spine' ? 204 : 156;
  const rightGutter = mode === 'spine' ? 204 : 188;
  const chromeW = (OUTER_PAD + INNER_PAD) * 2 + leftGutter + rightGutter;
  const maxCols = containerW >= 720 ? 4 : (containerW >= 500 ? 3 : 2);

  let requiredW = chromeW + maxCols * CARD_MIN_W + (maxCols - 1) * H_GAP;
  if (mode === 'spine') {
    requiredW = Math.max(requiredW, chromeW + 268 + 256 + 252);
  }
  const layoutW = Math.max(containerW, Math.ceil(requiredW));
  const boxX = OUTER_PAD, boxW = layoutW - OUTER_PAD * 2;
  const nodesLeftBound = boxX + INNER_PAD + leftGutter;
  const nodesRightBound = boxX + boxW - INNER_PAD - rightGutter;
  const nodesRegionW = Math.max(CARD_MIN_W, nodesRightBound - nodesLeftBound);
  const nodesCenterX = (nodesLeftBound + nodesRightBound) / 2;

  Object.keys(WCG_LAYOUT).forEach(k => delete WCG_LAYOUT[k]);

  const legendBox = wcgBuildLegend(boxX, boxW);
  let curY = legendBox.y + legendBox.h + 24;
  const ioW = wcgClamp(Math.round(nodesRegionW * 0.56), 280, 440);
  WCG_LAYOUT.obs_input = { x: Math.round(nodesCenterX - ioW / 2), y: curY, w: ioW, h: IO_H };
  curY += IO_H + 68;

  const slot2Y = curY;
  const tierHeaders = [], spineConnectors = [];
  let idleShelfBox = null;
  const focusHiddenNodes = new Set();

  function placeRow(ids, y, cardH, minW, maxW, colGap, extra) {
    if (!ids.length) return y;
    const k = ids.length;
    const gap = Math.max(H_GAP, colGap);
    const raw = Math.floor((nodesRegionW - gap * (k - 1)) / k);
    const w = wcgClamp(raw, minW, maxW);
    const totalW = k * w + (k - 1) * gap;
    const startX = Math.round(nodesCenterX - totalW / 2);
    ids.forEach((id, idx) => {
      WCG_LAYOUT[id] = Object.assign({ x: startX + idx * (w + gap), y, w, h: cardH }, extra || {});
    });
    return y + cardH;
  }

  if (mode === 'spine') {
    const branchGap = wcgClamp(Math.round(nodesRegionW * 0.30), 248, 300);
    const cardsAvail = Math.max(516, nodesRegionW - branchGap);
    const spineW = wcgClamp(Math.round(cardsAvail * 0.51), 264, 312);
    const branchW = wcgClamp(cardsAvail - spineW, 248, 296);
    const pairW = spineW + branchGap + branchW;
    const spineX = Math.round(nodesCenterX - pairW / 2);
    const branchX = spineX + spineW + branchGap;

    WCG_LAYOUT.obs_input.w = wcgClamp(spineW + 52, 290, 400);
    WCG_LAYOUT.obs_input.x = wcgClamp(Math.round(spineX + spineW / 2 - WCG_LAYOUT.obs_input.w / 2), nodesLeftBound, nodesRightBound - WCG_LAYOUT.obs_input.w);

    curY = slot2Y + 58;
    tierHeaders.push({ x: spineX, y: curY, text: '🧬 MISSION SPINE (主任務縱向流水線)', color: '#c084fc' });
    tierHeaders.push({ x: branchX, y: curY, text: '⚡ ATOMIC CALLEES (右側水平分支)', color: '#34d399' });
    curY += 24;

    const spineStages = [];
    if (hasMain) {
      WCG_LAYOUT.main_loop = { x: spineX, y: curY, w: spineW, h: CARD_H, zone: 'spine' };
      spineStages.push('main_loop');
      curY += CARD_H + 98;
    }
    if (sfById.steal_and_sell_car) {
      WCG_LAYOUT.steal_and_sell_car = { x: spineX, y: curY, w: spineW, h: CARD_H, zone: 'spine' };
      spineStages.push('steal_and_sell_car');
      curY += CARD_H + 98;
    }
    const s2Top = curY, s2SubGap = 68;
    if (sfById.qte_lockpick) WCG_LAYOUT.qte_lockpick = { x: branchX, y: s2Top, w: branchW, h: CARD_H, zone: 'branch' };
    if (sfById.k3_hotwire) WCG_LAYOUT.k3_hotwire = { x: branchX, y: s2Top + CARD_H + s2SubGap, w: branchW, h: CARD_H, zone: 'branch' };
    const s2BandH = (sfById.qte_lockpick && sfById.k3_hotwire) ? (CARD_H * 2 + s2SubGap) : CARD_H;
    if (sfById.steal_car) {
      WCG_LAYOUT.steal_car = { x: spineX, y: Math.round(s2Top + (s2BandH - CARD_H) / 2), w: spineW, h: CARD_H, zone: 'spine' };
      spineStages.push('steal_car');
    }
    curY = s2Top + s2BandH + 76;

    const s3bTop = curY;
    if (sfById.set_paynspray_waypoint) {
      WCG_LAYOUT.set_paynspray_waypoint = { x: spineX, y: s3bTop, w: spineW, h: CARD_H, zone: 'spine' };
      spineStages.push('set_paynspray_waypoint');
    }
    if (sfById.navigate_menu_atlas) WCG_LAYOUT.navigate_menu_atlas = { x: branchX, y: s3bTop, w: branchW, h: CARD_H, zone: 'branch' };
    curY = s3bTop + CARD_H + 76;

    if (sfById.opt_a_toggle_shield) {
      WCG_LAYOUT.opt_a_toggle_shield = { x: spineX, y: curY, w: spineW, h: CARD_H, zone: 'spine' };
      spineStages.push('opt_a_toggle_shield');
    }
    if (sfById.switch_seat) WCG_LAYOUT.switch_seat = { x: branchX, y: curY, w: branchW, h: CARD_H, zone: 'branch' };
    curY += CARD_H + 80;

    if (sfById.sell_car_menu) {
      WCG_LAYOUT.sell_car_menu = { x: spineX, y: curY, w: spineW, h: CARD_H, zone: 'spine' };
      spineStages.push('sell_car_menu');
    }
    if (sfById.opt_a_driving_shield) WCG_LAYOUT.opt_a_driving_shield = { x: branchX, y: curY, w: branchW, h: CARD_H, zone: 'branch' };
    curY += CARD_H;

    const unplaced = sfNodes.filter(n => !WCG_LAYOUT[n.id]).map(n => n.id);
    if (unplaced.length) {
      curY += 72;
      tierHeaders.push({ x: nodesLeftBound, y: curY - 14, text: `🧩 AUXILIARY & SYSID SKILLS (${unplaced.length})`, color: '#7dd3fc' });
      curY += 10;
      const auxCols = wcgClamp(Math.floor((nodesRegionW + H_GAP) / (CARD_MIN_W + H_GAP)), 2, 4);
      const auxRows = wcgSplitBalancedRows(unplaced, auxCols);
      auxRows.forEach((rIds, rIdx) => {
        curY = placeRow(rIds, curY, CARD_H, CARD_MIN_W, CARD_MAX_W, H_GAP, { zone: 'branch' });
        if (rIdx < auxRows.length - 1) curY += V_GAP_ROW;
      });
    }
    const directCalls = new Set(edges.filter(e => e && e.type === 'call').map(e => `${e.from}->${e.to}`));
    for (let i = 0; i < spineStages.length - 1; i++) {
      const aId = spineStages[i], bId = spineStages[i + 1];
      if (!directCalls.has(`${aId}->${bId}`) && WCG_LAYOUT[aId] && WCG_LAYOUT[bId]) {
        spineConnectors.push({ x: Math.round(WCG_LAYOUT[aId].x + WCG_LAYOUT[aId].w / 2), y1: WCG_LAYOUT[aId].y + WCG_LAYOUT[aId].h + 4, y2: WCG_LAYOUT[bId].y - 5 });
      }
    }
  } else if (mode === 'focus') {
    const focusStack = wcgResolveFocusStack(nodes, edges, cg, mf);
    const stackSet = new Set(focusStack);
    const leafId = focusStack[focusStack.length - 1];
    const callEdges = edges.filter(e => e && e.type === 'call');
    let directCallees = callEdges.filter(e => e.from === leafId && !stackSet.has(e.to) && sfById[e.to]).map(e => e.to);
    if (!directCallees.length && focusStack.length >= 2) {
      const parentId = focusStack[focusStack.length - 2];
      directCallees = callEdges.filter(e => e.from === parentId && !stackSet.has(e.to) && sfById[e.to]).map(e => e.to);
    }
    const focusPref = ['steal_car', 'set_paynspray_waypoint', 'opt_a_toggle_shield', 'sell_car_menu', 'qte_lockpick', 'k3_hotwire', 'switch_seat', 'lock_and_approach_target', 'navigate_menu_atlas'];
    const focusRank = Object.fromEntries(focusPref.map((id, i) => [id, i]));
    directCallees = Array.from(new Set(directCallees)).sort((a, b) => (focusRank[a] ?? 99) - (focusRank[b] ?? 99));
    const directSet = new Set(directCallees);
    const idleIds = sfNodes.map(n => n.id).filter(id => !stackSet.has(id) && !directSet.has(id));

    curY = slot2Y + 58;
    tierHeaders.push({ x: nodesLeftBound, y: curY, text: `🎯 ACTIVE CALL STACK (${focusStack.join(' ──► ')})`, color: '#86efac' });
    curY += 22;
    const stackW = wcgClamp(Math.round(nodesRegionW * 0.54), 280, 390);
    focusStack.forEach((id, idx) => {
      WCG_LAYOUT[id] = { x: Math.round(nodesCenterX - stackW / 2), y: curY, w: stackW, h: CARD_H, zone: 'focus_stack' };
      curY += CARD_H + (idx < focusStack.length - 1 ? 98 : 0);
    });
    if (directCallees.length) {
      curY += V_GAP_TIER;
      tierHeaders.push({ x: nodesLeftBound, y: curY - 14, text: `⚡ DIRECT CALLEES · 直接子技能 (${directCallees.length})`, color: '#38bdf8' });
      curY += 10;
      const cRows = wcgSplitBalancedRows(directCallees, maxCols);
      cRows.forEach((rIds, rIdx) => {
        curY = placeRow(rIds, curY, CARD_H, CARD_MIN_W, CARD_MAX_W, H_GAP, { zone: 'focus_callee' });
        if (rIdx < cRows.length - 1) curY += V_GAP_ROW;
      });
    }
    if (idleIds.length) {
      curY += 68;
      const shelfTop = curY;
      const shelfCols = wcgClamp(Math.floor((nodesRegionW + H_GAP) / (212 + H_GAP)), 2, 4);
      const sRows = wcgSplitBalancedRows(idleIds, shelfCols);
      curY += 46;
      sRows.forEach((rIds, rIdx) => {
        curY = placeRow(rIds, curY, IDLE_H, 206, 256, H_GAP, { compact: true, zone: 'idle_shelf' });
        if (rIdx < sRows.length - 1) curY += 62;
      });
      curY += 20;
      idleShelfBox = { x: nodesLeftBound - 14, y: shelfTop, w: nodesRegionW + 28, h: curY - shelfTop, count: idleIds.length };
      idleIds.forEach(id => focusHiddenNodes.add(id));
    }
  } else {
    curY = slot2Y + 58;
    if (hasMain) {
      tierHeaders.push({ x: nodesLeftBound, y: curY, text: 'TIER 0 · OUTER LOOP', color: '#c084fc' });
      curY += 20;
      curY = placeRow(['main_loop'], curY, CARD_H, 260, 360, H_GAP, { zone: 'tier0' });
      curY += V_GAP_TIER;
    }
    const orchIds = sfNodes.filter(n => n.tier === 'orchestrator' && n.id !== 'main_loop').map(n => n.id);
    if (orchIds.length) {
      tierHeaders.push({ x: nodesLeftBound, y: curY - 14, text: 'TIER 1 · ORCHESTRATOR', color: '#a78bfa' });
      curY += 10;
      const oRows = wcgSplitBalancedRows(orchIds, maxCols);
      oRows.forEach((rIds, rIdx) => {
        curY = placeRow(rIds, curY, CARD_H, 260, 360, H_GAP, { zone: 'tier1' });
        if (rIdx < oRows.length - 1) curY += V_GAP_ROW;
      });
      curY += V_GAP_TIER;
    }
    const domPref = ['steal_car', 'set_paynspray_waypoint', 'opt_a_toggle_shield', 'opt_a_driving_shield'];
    const domRank = Object.fromEntries(domPref.map((id, i) => [id, i]));
    const domIds = sfNodes.filter(n => n.tier === 'domain').map(n => n.id).sort((a, b) => (domRank[a] ?? 99) - (domRank[b] ?? 99));
    if (domIds.length) {
      tierHeaders.push({ x: nodesLeftBound, y: curY - 14, text: 'TIER 2 · DOMAIN SKILLS', color: '#38bdf8' });
      curY += 10;
      const dRows = wcgSplitBalancedRows(domIds, maxCols);
      dRows.forEach((rIds, rIdx) => {
        curY = placeRow(rIds, curY, CARD_H, CARD_MIN_W, CARD_MAX_W, H_GAP, { zone: 'tier2' });
        if (rIdx < dRows.length - 1) curY += V_GAP_ROW;
      });
      curY += V_GAP_TIER;
    }
    const atomicPref = ['qte_lockpick', 'k3_hotwire', 'navigate_menu_atlas', 'switch_seat', 'set_paynspray_waypoint', 'sell_car_menu', 'lock_and_approach_target', 'qte_mash_square', 'qte_prompt_guard', 'sysid_pack_a_nearmiss_brake_swerve', 'sysid_pack_b_scurve_accel', 'sysid_pack_c_curb_parallel'];
    const atomicRank = Object.fromEntries(atomicPref.map((id, i) => [id, i]));
    const atomicIds = sfNodes.filter(n => n.tier === 'atomic').map(n => n.id).sort((a, b) => (atomicRank[a] ?? 99) - (atomicRank[b] ?? 99));
    if (atomicIds.length) {
      tierHeaders.push({ x: nodesLeftBound, y: curY - 14, text: `TIER 3 · ATOMIC / LEAF SKILLS (${maxCols} 欄平衡階層)`, color: '#34d399' });
      curY += 10;
      const aRows = wcgSplitBalancedRows(atomicIds, maxCols);
      aRows.forEach((rIds, rIdx) => {
        curY = placeRow(rIds, curY, CARD_H, CARD_MIN_W, CARD_MAX_W, H_GAP, { zone: 'tier3' });
        if (rIdx < aRows.length - 1) curY += V_GAP_ROW;
      });
    }
  }

  const slot2H = curY - slot2Y + 34;
  const slot2Title = `SLOT 2 · SKILL FSM (${sfNodes.length} SFs · 60 Hz · 0% GPU)`;
  const slot2Box = { x: boxX, y: slot2Y, w: boxW, h: slot2H, title: slot2Title };

  const busTop = slot2Y + slot2H, busBot = busTop + 86;
  const busPillW = Math.min(540, boxW - 40);
  const busText = `🛡️ 60 Hz Enforcement Bus · ALL ${sfNodes.length} SF → checkStaticGuards (K2–K6)`;
  const bus = { x: Math.round(nodesCenterX), top: busTop, bot: busBot, pillW: busPillW, text: busText };

  const slot1Y = busBot + 8;
  let gfY = slot1Y + 56;
  const gfMinW = 204, gfGap = 32;
  const gfCols = wcgClamp(Math.floor((nodesRegionW + gfGap) / (gfMinW + gfGap)), 2, 5);
  const gfRows = wcgSplitBalancedRows(gfNodes.map(n => n.id), gfCols);
  gfRows.forEach((rIds, rIdx) => {
    gfY = placeRow(rIds, gfY, CARD_H, gfMinW, CARD_MAX_W, gfGap, { zone: 'gf' });
    if (rIdx < gfRows.length - 1) gfY += V_GAP_ROW;
  });
  const slot1H = gfY - slot1Y + 26;
  const slot1Title = 'SLOT 1 · GUARD FSM (GF K2–K6) — Immutable static_guards.js + 9-Stage Hard Action Masks';
  const slot1Box = { x: boxX, y: slot1Y, w: boxW, h: slot1H, title: slot1Title };

  const outY = slot1Y + slot1H + 72;
  WCG_LAYOUT.dualsense_output = { x: Math.round(nodesCenterX - ioW / 2), y: outY, w: ioW, h: IO_H };
  const layoutH = outY + IO_H + 28;

  const placedVals = Object.values(WCG_LAYOUT);
  const minNodeX = placedVals.length ? Math.min(...placedVals.map(p => p.x)) : nodesLeftBound;
  const maxNodeRight = placedVals.length ? Math.max(...placedVals.map(p => p.x + p.w)) : nodesRightBound;

  wcgCurrentLayout = {
    mode, containerW, containerH, layoutW, layoutH, maxCols,
    nodesLeftBound: Math.min(nodesLeftBound, minNodeX),
    nodesRightBound: Math.max(nodesRightBound, maxNodeRight),
    nodes: WCG_LAYOUT, legendBox, slot2Box, slot1Box, bus,
    tierHeaders, spineConnectors, idleShelfBox, focusHiddenNodes
  };
  const metaEl = document.getElementById('wcgMetaBadge');
  if (metaEl) {
    const ml = mode === 'spine' ? '縱向脊柱 · 左右分支' : (mode === 'focus' ? '聚焦呼叫堆疊' : `${maxCols} 欄平衡階層`);
    metaEl.textContent = `${ml} · ${layoutW}×${layoutH}`;
  }
  return wcgCurrentLayout;
}

function wcgRectsOverlap(a, b, pad = 0) {
  return (a.x < b.x + b.w + pad) && (a.x + a.w + pad > b.x) &&
         (a.y < b.y + b.h + pad) && (a.y + a.h + pad > b.y);
}

function wcgHasCloseRightNeighbor(nodeId) {
  const a = WCG_LAYOUT[nodeId];
  if (!a) return false;
  if (a.x + a.w + 132 > wcgCurrentLayout.layoutW) return true;
  for (const [oid, b] of Object.entries(WCG_LAYOUT)) {
    if (oid === nodeId) continue;
    const yOv = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y) > -18;
    if (yOv && b.x >= a.x + a.w - 4 && (b.x - (a.x + a.w)) < 160) return true;
  }
  return false;
}

function wcgHasNodeInVerticalBand(topY, botY, ignoreA, ignoreB) {
  if (botY <= topY + 6) return false;
  for (const [id, n] of Object.entries(WCG_LAYOUT)) {
    if (id === ignoreA || id === ignoreB) continue;
    if (n.y < botY - 4 && (n.y + n.h) > topY + 4) return true;
  }
  return false;
}

function wcgHasHorizontalBlocker(nodeId, targetX) {
  const a = WCG_LAYOUT[nodeId];
  if (!a) return false;
  const minX = targetX < a.x ? targetX : (a.x + a.w);
  const maxX = targetX < a.x ? a.x : targetX;
  for (const [id, b] of Object.entries(WCG_LAYOUT)) {
    if (id === nodeId) continue;
    const yOv = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y) > -6;
    if (yOv && b.x < maxX - 2 && (b.x + b.w) > minX + 2) return true;
  }
  return false;
}

function wcgFindClearHorizontalY(preferredY, x1, x2, ignoreId, dir = 1) {
  const loX = Math.min(x1, x2) + 2, hiX = Math.max(x1, x2) - 2;
  let y = preferredY;
  for (let iter = 0; iter < 12; iter++) {
    let blocker = null;
    for (const [id, n] of Object.entries(WCG_LAYOUT)) {
      if (id === ignoreId) continue;
      if (n.x < hiX && (n.x + n.w) > loX && y >= n.y - 6 && y <= n.y + n.h + 6) { blocker = n; break; }
    }
    if (!blocker) return y;
    y = dir >= 0 ? (blocker.y + blocker.h + 18) : (blocker.y - 18);
  }
  return y;
}

function wcgRoundedOrthoPath(pts, radius = 12) {
  const clean = [];
  for (const p of pts) {
    if (!clean.length || Math.hypot(p.x - clean[clean.length - 1].x, p.y - clean[clean.length - 1].y) > 0.6) {
      clean.push({ x: Math.round(p.x * 10) / 10, y: Math.round(p.y * 10) / 10 });
    }
  }
  if (clean.length < 2) return '';
  let d = `M ${clean[0].x} ${clean[0].y}`;
  for (let i = 1; i < clean.length - 1; i++) {
    const prev = clean[i - 1], cur = clean[i], next = clean[i + 1];
    const v1x = cur.x - prev.x, v1y = cur.y - prev.y, v2x = next.x - cur.x, v2y = next.y - cur.y;
    const len1 = Math.hypot(v1x, v1y), len2 = Math.hypot(v2x, v2y);
    if (len1 < 0.5 || len2 < 0.5) continue;
    const r = Math.min(radius, len1 * 0.42, len2 * 0.42);
    const ax = Math.round((cur.x - (v1x / len1) * r) * 10) / 10, ay = Math.round((cur.y - (v1y / len1) * r) * 10) / 10;
    const bx = Math.round((cur.x + (v2x / len2) * r) * 10) / 10, by = Math.round((cur.y + (v2y / len2) * r) * 10) / 10;
    d += ` L ${ax} ${ay} Q ${cur.x} ${cur.y}, ${bx} ${by}`;
  }
  const last = clean[clean.length - 1];
  return d + ` L ${last.x} ${last.y}`;
}

function wcgCompactEdgeLabel(e, counts, recentReturns) {
  if (e.type === 'loop') {
    let base = e.shortLabel || e.label || '↺ LOOP';
    const cVal = Number((counts && counts[e.from]) || 0);
    return cVal > 0 ? `${base} (×${cVal})` : base;
  }
  if (e.type === 'pipeline') return '60Hz obs + mlAct + cv';
  if (e.type === 'gf_to_sf') return '⚡ k3NeedsHotwire';
  if (e.type === 'return') {
    const liveRsn = recentReturns && recentReturns.get(`${e.from}->${e.to}`);
    if (liveRsn) return `↩ {${liveRsn.length > 22 ? liveRsn.slice(0, 20) + '…' : liveRsn}}`;
    const inner = String(e.label || '').replace(/^↩\s*/, '').replace(/^\{|\}$/g, '').trim();
    const parts = inner.split('|').map(s => s.trim()).filter(Boolean);
    const compact = parts.length > 1 ? `${parts[0]} | ${parts[1]}` : (parts[0] || 'done');
    return `↩ {${compact.length > 22 ? compact.slice(0, 20) + '…' : compact}}`;
  }
  const raw = String(e.label || '');
  return raw.length > 22 ? raw.slice(0, 20) + '…' : raw;
}

function wcgBuildObstacles(L) {
  const obs = [];
  for (const [id, n] of Object.entries(WCG_LAYOUT)) obs.push({ x: n.x - 6, y: n.y - 6, w: n.w + 12, h: n.h + 12 });
  obs.push({ x: L.legendBox.x, y: L.legendBox.y, w: L.legendBox.w, h: L.legendBox.h + 4 });
  obs.push({ x: L.slot2Box.x + 10, y: L.slot2Box.y + 6, w: Math.min(L.slot2Box.w - 20, L.slot2Box.title.length * 8.4 + 24), h: 28 });
  obs.push({ x: L.slot1Box.x + 10, y: L.slot1Box.y + 6, w: Math.min(L.slot1Box.w - 20, L.slot1Box.title.length * 8.4 + 24), h: 28 });
  obs.push({ x: L.bus.x - L.bus.pillW / 2 - 4, y: L.bus.top + 22, w: L.bus.pillW + 8, h: 36 });
  L.tierHeaders.forEach(th => obs.push({ x: th.x - 4, y: th.y - 14, w: Math.max(180, th.text.length * 8.2), h: 20 }));
  if (L.idleShelfBox) obs.push({ x: L.idleShelfBox.x + 8, y: L.idleShelfBox.y + 6, w: Math.min(L.idleShelfBox.w - 16, 420), h: 24 });
  return obs;
}

function wcgPlacePill(desiredCx, desiredCy, pw, ph, obstacles, L, maxRadius = 150) {
  const minCx = L.slot2Box.x + pw / 2 + 10, maxCx = Math.max(minCx, L.slot2Box.x + L.slot2Box.w - pw / 2 - 10);
  const minCy = ph / 2 + 12, maxCy = Math.max(minCy, L.layoutH - ph / 2 - 12);
  const baseCx = wcgClamp(desiredCx, minCx, maxCx), baseCy = wcgClamp(desiredCy, minCy, maxCy);
  const dySteps = [0, -14, 14, -26, 26, -38, 38, -52, 52];
  const dxSteps = [0, -28, 28, -56, 56, -88, 88, -120, 120, -150, 150];
  const cands = [];
  for (const dy of dySteps) for (const dx of dxSteps) {
    const dist = Math.hypot(dx, dy * 1.25);
    if (dist <= maxRadius) cands.push({ dx, dy, dist });
  }
  cands.sort((a, b) => a.dist - b.dist);
  for (const c of cands) {
    const cx = wcgClamp(baseCx + c.dx, minCx, maxCx), cy = wcgClamp(baseCy + c.dy, minCy, maxCy);
    const box = { x: cx - pw / 2, y: cy - ph / 2, w: pw, h: ph };
    let hit = false;
    for (const ob of obstacles) { if (wcgRectsOverlap(box, ob, 0)) { hit = true; break; } }
    if (!hit) return { cx, cy, x: box.x, y: box.y, w: pw, h: ph };
  }
  return null;
}

function wcgBuildAllEdgeGeometries(L, nodes, edges, counts, recentReturns) {
  const vis = [];
  for (const e of edges) {
    if (!e || e.type === 'sf_to_gf') continue;
    if (!WCG_LAYOUT[e.from] || !WCG_LAYOUT[e.to]) continue;
    if (L.mode === 'focus' && L.focusHiddenNodes.size) {
      const aIdle = L.focusHiddenNodes.has(e.from), bIdle = L.focusHiddenNodes.has(e.to);
      const isSel = webSelectedCgNodeId === e.from || webSelectedCgNodeId === e.to;
      if ((aIdle || bIdle) && !isSel && (e.type === 'call' || e.type === 'return' || e.type === 'loop' || e.type === 'gf_to_sf')) continue;
    }
    vis.push(e);
  }
  const callEdges = vis.filter(e => e.type === 'call' || e.type === 'sf_to_sf');
  const pairInfo = new Map(), leftPairs = [], rightPairs = [];
  const downByCaller = {}, downByCallee = {}, rightByCaller = {};
  const centerX = (L.nodesLeftBound + L.nodesRightBound) / 2;

  for (const ce of callEdges) {
    const a = WCG_LAYOUT[ce.from], b = WCG_LAYOUT[ce.to];
    const key = `${ce.from}->${ce.to}`;
    const isRB = (L.mode === 'spine') && (b.x >= a.x + a.w + 48) && (Math.abs((b.y + b.h / 2) - (a.y + a.h / 2)) <= 160);
    if (isRB) {
      pairInfo.set(key, { kind: 'horizontal_right', caller: ce.from, callee: ce.to });
      (rightByCaller[ce.from] = rightByCaller[ce.from] || []).push(ce.to);
      continue;
    }
    const isDD = (b.y >= a.y + a.h + 44) && !wcgHasNodeInVerticalBand(a.y + a.h, b.y, ce.from, ce.to);
    if (isDD) {
      pairInfo.set(key, { kind: 'vertical_direct', caller: ce.from, callee: ce.to });
      (downByCaller[ce.from] = downByCaller[ce.from] || []).push(ce.to);
      (downByCallee[ce.to] = downByCallee[ce.to] || []).push(ce.from);
      continue;
    }
    const side = (L.mode === 'spine') ? ((b.zone === 'spine' && a.zone === 'spine') ? 'left' : 'right') : ((b.x + b.w / 2) <= centerX ? 'left' : 'right');
    const info = { kind: side === 'left' ? 'left_gutter' : 'right_gutter', caller: ce.from, callee: ce.to, side };
    pairInfo.set(key, info);
    if (side === 'left') leftPairs.push(info); else rightPairs.push(info);
  }

  Object.values(downByCaller).forEach(l => l.sort((u, v) => (WCG_LAYOUT[u].x + WCG_LAYOUT[u].w / 2) - (WCG_LAYOUT[v].x + WCG_LAYOUT[v].w / 2)));
  Object.values(downByCallee).forEach(l => l.sort((u, v) => (WCG_LAYOUT[u].x + WCG_LAYOUT[u].w / 2) - (WCG_LAYOUT[v].x + WCG_LAYOUT[v].w / 2)));
  Object.values(rightByCaller).forEach(l => l.sort((u, v) => WCG_LAYOUT[u].y - WCG_LAYOUT[v].y));
  leftPairs.sort((u, v) => Math.abs(WCG_LAYOUT[u.callee].y - WCG_LAYOUT[u.caller].y) - Math.abs(WCG_LAYOUT[v.callee].y - WCG_LAYOUT[v.caller].y));
  rightPairs.sort((u, v) => Math.abs(WCG_LAYOUT[u.callee].y - WCG_LAYOUT[u.caller].y) - Math.abs(WCG_LAYOUT[v.callee].y - WCG_LAYOUT[v.caller].y));
  leftPairs.forEach((p, idx) => { p.laneIdx = idx; });
  rightPairs.forEach((p, idx) => { p.laneIdx = idx; });

  const hasRightDepart = new Set(rightPairs.map(p => p.caller));
  const gfFbEdges = vis.filter(e => e.type === 'gf_to_sf');
  const gfIds = nodes.filter(n => n.kind === 'gf').map(n => n.id);
  const res = [];

  for (const e of vis) {
    const a = WCG_LAYOUT[e.from], b = WCG_LAYOUT[e.to];
    const ax = a.x + a.w / 2, ayBot = a.y + a.h, bx = b.x + b.w / 2, byTop = b.y;
    let d = '', pts = null, lx = null, ly = null, showPill = true, priority = 3;

    if (e.type === 'pipeline') {
      d = `M ${ax} ${ayBot} L ${bx} ${byTop}`;
      pts = [{ x: ax, y: ayBot }, { x: bx, y: byTop }];
      lx = ax + 96; ly = Math.round((ayBot + L.slot2Box.y) / 2); priority = 2;
    } else if (e.type === 'loop') {
      priority = 1;
      if (wcgHasCloseRightNeighbor(e.from) || hasRightDepart.has(e.from)) {
        const sx = a.x + a.w - 22, sy = a.y, tx = a.x + a.w - Math.min(72, Math.round(a.w * 0.34)), ty = a.y;
        d = `M ${sx} ${sy} C ${sx + 16} ${sy - 30}, ${tx - 16} ${ty - 30}, ${tx} ${ty}`;
        lx = (sx + tx) / 2; ly = a.y - 34;
      } else {
        const sx = a.x + a.w, sy = a.y + Math.round(a.h * 0.30), ty = a.y + Math.round(a.h * 0.72), bulge = 34;
        d = `M ${sx} ${sy} C ${sx + bulge} ${sy - 14}, ${sx + bulge} ${ty + 14}, ${sx} ${ty}`;
        lx = sx + bulge + 56; ly = Math.round(a.y + a.h * 0.50);
      }
    } else if (e.type === 'call' || e.type === 'sf_to_sf' || e.type === 'return') {
      const isRet = e.type === 'return';
      const callerId = isRet ? e.to : e.from, calleeId = isRet ? e.from : e.to;
      const info = pairInfo.get(`${callerId}->${calleeId}`);
      if (!info) continue;
      const ca = WCG_LAYOUT[callerId], cb = WCG_LAYOUT[calleeId];
      if (info.kind === 'horizontal_right') {
        const sibs = rightByCaller[callerId] || [calleeId];
        const sIdx = Math.max(0, sibs.indexOf(calleeId)), sCnt = Math.max(1, sibs.length);
        const shift = sCnt > 1 ? (sIdx - (sCnt - 1) / 2) * 20 : 0;
        const callSy = Math.round(ca.y + ca.h * 0.34 + shift), callTy = Math.round(cb.y + cb.h * 0.32);
        const retSy = Math.round(cb.y + cb.h * 0.70), retTy = Math.round(ca.y + ca.h * 0.70 + shift);
        const spanX = Math.max(80, cb.x - (ca.x + ca.w));
        if (!isRet) {
          const sx = ca.x + ca.w, tx = cb.x, c1x = sx + spanX * 0.44, c1y = callSy - 6, c2x = tx - spanX * 0.44, c2y = callTy - 6;
          d = `M ${sx} ${callSy} C ${c1x} ${c1y}, ${c2x} ${c2y}, ${tx} ${callTy}`;
          lx = wcgCubic(sx, c1x, c2x, tx, 0.48); ly = wcgCubic(callSy, c1y, c2y, callTy, 0.48) - 14; priority = 2;
        } else {
          const sx = cb.x, tx = ca.x + ca.w, c1x = sx - spanX * 0.44, c1y = retSy + 6, c2x = tx + spanX * 0.44, c2y = retTy + 6;
          d = `M ${sx} ${retSy} C ${c1x} ${c1y}, ${c2x} ${c2y}, ${tx} ${retTy}`;
          lx = wcgCubic(sx, c1x, c2x, tx, 0.52); ly = wcgCubic(retSy, c1y, c2y, retTy, 0.52) + 15; priority = 3;
        }
      } else if (info.kind === 'vertical_direct') {
        const outL = downByCaller[callerId] || [calleeId], outIdx = Math.max(0, outL.indexOf(calleeId)), outCnt = Math.max(1, outL.length);
        const outSpan = Math.min(ca.w - 56, (outCnt - 1) * 52), outOff = outCnt === 1 ? 0 : (-outSpan / 2 + (outIdx / (outCnt - 1)) * outSpan);
        const inL = downByCallee[calleeId] || [callerId], inIdx = Math.max(0, inL.indexOf(callerId)), inCnt = Math.max(1, inL.length);
        const inSpan = Math.min(cb.w - 56, (inCnt - 1) * 46), inOff = inCnt === 1 ? 0 : (-inSpan / 2 + (inIdx / (inCnt - 1)) * inSpan);
        const baseSx = Math.round(ca.x + ca.w / 2 + outOff), baseTx = Math.round(cb.x + cb.w / 2 + inOff);
        const y0 = ca.y + ca.h, y1 = cb.y, spanY = Math.max(56, y1 - y0);
        if (!isRet) {
          const sx = baseSx - 10, tx = baseTx - 10, c1y = y0 + spanY * 0.42, c2y = y1 - spanY * 0.42;
          d = `M ${sx} ${y0} C ${sx} ${c1y}, ${tx} ${c2y}, ${tx} ${y1}`;
          lx = wcgCubic(sx, sx, tx, tx, 0.30) - (Math.abs(sx - tx) < 30 ? 78 : 0); ly = y0 + Math.round(spanY * 0.28); priority = 2;
        } else {
          const sx = baseTx + 10, tx = baseSx + 10, bow = Math.abs(sx - tx) < 30 ? 22 : 10, c1y = y1 - spanY * 0.42, c2y = y0 + spanY * 0.42;
          d = `M ${sx} ${y1} C ${sx + bow} ${c1y}, ${tx + bow} ${c2y}, ${tx} ${y0}`;
          lx = wcgCubic(sx, sx + bow, tx + bow, tx, 0.30) + (Math.abs(sx - tx) < 30 ? 84 : 0); ly = y0 + Math.round(spanY * 0.66); priority = 3;
        }
      } else {
        const isLeft = info.side === 'left', laneStep = 14;
        const baseLaneX = isLeft
          ? Math.max(L.slot2Box.x + 14, L.nodesLeftBound - 24 - info.laneIdx * laneStep)
          : Math.min(L.slot2Box.x + L.slot2Box.w - 14, L.nodesRightBound + 24 + info.laneIdx * laneStep);
        const railX = isRet ? (isLeft ? Math.max(L.slot2Box.x + 8, baseLaneX - 5) : Math.min(L.slot2Box.x + L.slot2Box.w - 8, baseLaneX + 5)) : baseLaneX;
        const callerBlk = wcgHasHorizontalBlocker(callerId, railX), calleeBlk = wcgHasHorizontalBlocker(calleeId, railX);
        const portShift = (info.laneIdx % 4) * 10;
        let pathPts = [];
        if (!callerBlk) {
          const depX = isLeft ? ca.x : (ca.x + ca.w), depY = Math.round(ca.y + 22 + portShift + (isRet ? 6 : 0));
          pathPts.push({ x: depX, y: depY }, { x: railX, y: depY });
        } else {
          const escX = Math.round(ca.x + ca.w * (isLeft ? 0.28 : 0.72) + (isRet ? 6 : -6));
          const escY = Math.round(ca.y + ca.h + 16 + (info.laneIdx % 3) * 8 + (isRet ? 4 : 0));
          pathPts.push({ x: escX, y: ca.y + ca.h }, { x: escX, y: escY }, { x: railX, y: escY });
        }
        if (!calleeBlk) {
          const arrX = isLeft ? cb.x : (cb.x + cb.w), arrY = Math.round(cb.y + (isRet ? 58 : 28) + (info.laneIdx % 2) * 8);
          pathPts.push({ x: railX, y: arrY }, { x: arrX, y: arrY });
        } else {
          const entX = Math.round(cb.x + cb.w * (isLeft ? 0.28 : 0.72) + (isRet ? 6 : -6));
          const entY = Math.round(cb.y - 18 - (info.laneIdx % 3) * 8 - (isRet ? 4 : 0));
          pathPts.push({ x: railX, y: entY }, { x: entX, y: entY }, { x: entX, y: cb.y });
        }
        if (isRet) pathPts.reverse();
        pts = pathPts; d = wcgRoundedOrthoPath(pathPts, 10);
        const isHl = (webSelectedCgNodeId === e.from || webSelectedCgNodeId === e.to || (isRet && recentReturns && recentReturns.has(`${e.from}->${e.to}`)));
        if (!isRet) {
          const endPt = pathPts[pathPts.length - 1];
          lx = isLeft ? (railX + 54) : (railX - 54); ly = endPt.y - 16; priority = 4;
        } else {
          showPill = isHl;
          const midPt = pathPts[Math.floor(pathPts.length / 2)];
          lx = isLeft ? (railX + 56) : (railX - 56); ly = midPt.y; priority = 5;
        }
      }
    } else if (e.type === 'gf_to_sf') {
      const fbIdx = Math.max(0, gfFbEdges.indexOf(e));
      const fbBaseX = Math.min(L.slot2Box.x + L.slot2Box.w - 14, L.nodesRightBound + 92 + fbIdx * 13);
      const depX = Math.round(a.x + a.w * 0.5 + (fbIdx - 2) * 8), depCorrY = L.slot1Box.y + 40;
      const calleeBlk = wcgHasHorizontalBlocker(e.to, fbBaseX);
      let pathPts = [{ x: depX, y: a.y }, { x: depX, y: depCorrY }, { x: fbBaseX, y: depCorrY }];
      if (!calleeBlk) {
        const arrY = Math.round(b.y + b.h * 0.54 + (fbIdx % 2) * 8);
        pathPts.push({ x: fbBaseX, y: arrY }, { x: b.x + b.w, y: arrY });
      } else {
        const entX = Math.round(b.x + b.w * 0.72);
        const entY = wcgFindClearHorizontalY(Math.round(b.y + b.h + 16 + (fbIdx % 3) * 8), entX, fbBaseX, e.to, 1);
        pathPts.push({ x: fbBaseX, y: entY }, { x: entX, y: entY }, { x: entX, y: b.y + b.h });
      }
      pts = pathPts; d = wcgRoundedOrthoPath(pathPts, 10);
      showPill = (e.to === 'k3_hotwire');
      lx = fbBaseX - 58; ly = Math.round((L.bus.top + L.bus.bot) / 2); priority = 2;
    } else if (e.type === 'gf_to_output') {
      const gIdx = Math.max(0, gfIds.indexOf(e.from)), gCnt = Math.max(1, gfIds.length);
      const portSpan = Math.min(b.w - 64, (gCnt - 1) * 52);
      const tx = Math.round(bx + (gCnt === 1 ? 0 : (-portSpan / 2 + (gIdx / (gCnt - 1)) * portSpan)));
      if (!wcgHasNodeInVerticalBand(ayBot, byTop, e.from, e.to)) {
        const spanY = Math.max(36, byTop - ayBot);
        d = `M ${ax} ${ayBot} C ${ax} ${ayBot + spanY * 0.5}, ${tx} ${byTop - spanY * 0.5}, ${tx} ${byTop}`;
      } else {
        const isLeft = ax <= centerX;
        const gLane = isLeft ? Math.max(L.slot1Box.x + 16, L.nodesLeftBound - 24 - gIdx * 12) : Math.min(L.slot1Box.x + L.slot1Box.w - 16, L.nodesRightBound + 24 + gIdx * 12);
        const corrY1 = ayBot + 22 + (gIdx % 3) * 8, corrY2 = L.slot1Box.y + L.slot1Box.h + 24 + (gIdx % 3) * 8;
        pts = [{ x: ax, y: ayBot }, { x: ax, y: corrY1 }, { x: gLane, y: corrY1 }, { x: gLane, y: corrY2 }, { x: tx, y: corrY2 }, { x: tx, y: byTop }];
        d = wcgRoundedOrthoPath(pts, 10);
      }
      showPill = false;
    }
    if (d) res.push({ edge: e, d, pts, lx, ly, showPill, priority });
  }

  const obstacles = wcgBuildObstacles(L);
  res.filter(r => r.showPill && r.lx !== null && r.ly !== null)
    .sort((u, v) => u.priority - v.priority)
    .forEach(r => {
      const txt = wcgCompactEdgeLabel(r.edge, counts, recentReturns);
      const charW = r.edge.type === 'loop' ? 7.8 : 6.9;
      const maxW = r.edge.type === 'return' ? 210 : 196;
      const pw = Math.min(maxW, Math.max(76, Math.ceil(txt.length * charW + 18)));
      const ph = 20;
      const placed = wcgPlacePill(r.lx, r.ly, pw, ph, obstacles, L, 150);
      if (placed) {
        r.pill = { cx: placed.cx, cy: placed.cy, w: pw, h: ph, text: txt };
        obstacles.push({ x: placed.x - 4, y: placed.y - 4, w: pw + 8, h: ph + 8 });
      } else {
        r.pill = null;
      }
    });
  return res;
}

function openWebCgNodeInEditor(nid) {
  const wrap = document.getElementById('webCgEditorWrap');
  const frame = document.getElementById('webCgEditorFrame');
  const btn = document.getElementById('btnToggleEmbedEditor');
  if (!wrap || !frame) return;
  if (wrap.style.display === 'none') {
    wrap.style.display = 'block';
    if (btn) { btn.textContent = '▲ 收合內嵌節點編輯器'; btn.classList.add('on'); }
  }
  const targetSrc = `/api/v3/fsm/graph.html?autolive=1&node=${encodeURIComponent(nid)}`;
  if (!frame.getAttribute('src')) {
    frame.setAttribute('src', targetSrc);
  } else if (frame.contentWindow) {
    try { frame.contentWindow.postMessage({ type: 'selectFsmNode', nodeId: nid }, '*'); } catch (_) {}
  }
  wrap.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function selectWebCgNode(nid) {
  webSelectedCgNodeId = (webSelectedCgNodeId === nid) ? null : nid;
  if (webSelectedCgNodeId) {
    const frame = document.getElementById('webCgEditorFrame');
    const wrap = document.getElementById('webCgEditorWrap');
    if (wrap && wrap.style.display !== 'none' && frame && frame.contentWindow) {
      try { frame.contentWindow.postMessage({ type: 'selectFsmNode', nodeId: webSelectedCgNodeId }, '*'); } catch (_) {}
    }
  }
  if (lastFsmLampsData) renderWebCallGraphSVG(lastFsmLampsData);
}

function toggleEmbeddedGraphEditor() {
  const wrap = document.getElementById('webCgEditorWrap');
  const frame = document.getElementById('webCgEditorFrame');
  const btn = document.getElementById('btnToggleEmbedEditor');
  if (!wrap || !frame) return;
  const open = wrap.style.display === 'none';
  wrap.style.display = open ? 'block' : 'none';
  if (open && !frame.getAttribute('src')) {
    const nodeParam = webSelectedCgNodeId ? `&node=${encodeURIComponent(webSelectedCgNodeId)}` : '';
    frame.setAttribute('src', `/api/v3/fsm/graph.html?autolive=1${nodeParam}`);
  }
  if (btn) {
    btn.textContent = open ? '▲ 收合內嵌節點編輯器' : '🎛️ 展開內嵌節點編輯器';
    btn.classList.toggle('on', open);
  }
}

function renderWebCallGraphSVG(d) {
  const svg = document.getElementById('webCallGraphSvg');
  if (!svg || !d || !d.callGraph) return;
  const wrap = document.getElementById('webCgSvgWrap');
  const rect = wrap ? wrap.getBoundingClientRect() : { width: 1100, height: 720 };
  const cw = rect.width >= 80 ? rect.width : (wcgState.lastLayoutW || 1100);
  const ch = rect.height >= 80 ? rect.height : 720;

  const cg = d.callGraph;
  const nodes = Array.isArray(cg.nodes) ? cg.nodes : [];
  const edges = Array.isArray(cg.edges) ? cg.edges : [];
  const mf = d.minimalFSM || {};
  const gf = mf.guardFlags || {};
  const counts = (cg.callCounts && typeof cg.callCounts === 'object') ? cg.callCounts : {};
  const transitions = Array.isArray(cg.recentTransitions) ? cg.recentTransitions : [];
  const stack = Array.isArray(cg.activeCallStack) ? cg.activeCallStack : [];

  const prevLayoutW = wcgCurrentLayout.layoutW;
  const nextFocusSig = wcgState.layoutMode === 'focus' ? wcgResolveFocusStack(nodes, edges, cg, mf).join('>') : '';
  const focusChanged = wcgState.layoutMode === 'focus' && nextFocusSig !== wcgState.lastFocusSig;
  wcgState.lastFocusSig = nextFocusSig;

  const L = wcgComputeLayout(cw, ch, wcgState.layoutMode, nodes, edges, cg, mf);
  wcgState.lastLayoutW = Math.round(cw);
  if ((!wcgState.initializedFit || Math.abs(L.layoutW - prevLayoutW) >= 8 || focusChanged) && rect.width >= 80 && wcgState.zoomMode === 'fit') {
    const availW = Math.max(220, cw - 28), availH = Math.max(180, ch - 28);
    const fitZoom = wcgClamp(Math.min(availW / L.layoutW, availH / L.layoutH), 0.12, 1.35);
    wcgState.zoom = fitZoom;
    wcgState.panX = Math.round((cw - L.layoutW * fitZoom) / 2);
    wcgState.panY = Math.round((ch - L.layoutH * fitZoom) / 2);
    wcgState.initializedFit = true;
  }

  const activeSet = new Set(mf.active ? stack : []);
  const activeCallPairs = new Set();
  if (mf.active) {
    for (let i = 0; i < stack.length - 1; i++) activeCallPairs.add(`${stack[i]}->${stack[i + 1]}`);
  }
  const recentReturns = new Map();
  const recentLoops = new Set();
  const curStep = Number(mf.stepCount || 0);
  transitions.slice(-5).forEach((tr, idx, arr) => {
    if (!tr) return;
    const trStep = Number(tr.step || 0);
    const recent = (idx >= arr.length - 3) || (curStep > 0 && trStep > 0 && (curStep - trStep) <= 240);
    if (!recent) return;
    const tp = String(tr.type || '').toLowerCase();
    if (tp === 'return' && tr.from && tr.to) recentReturns.set(`${tr.from}->${tr.to}`, String(tr.reason || ''));
    if (tp === 'loop' && (tr.from || tr.to)) recentLoops.add(String(tr.from || tr.to));
  });

  const out = [];
  out.push(`<defs>
    <marker id="wcg-call" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse"><path d="M0 1.2 L9 5 L0 8.8 z" fill="#38bdf8"/></marker>
    <marker id="wcg-ret" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse"><path d="M0 1.2 L9 5 L0 8.8 z" fill="#34d399"/></marker>
    <marker id="wcg-loop" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse"><path d="M0 1.2 L9 5 L0 8.8 z" fill="#c084fc"/></marker>
    <marker id="wcg-fb" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse"><path d="M0 1.2 L9 5 L0 8.8 z" fill="#fbbf24"/></marker>
    <marker id="wcg-pipe" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse"><path d="M0 1.2 L9 5 L0 8.8 z" fill="#94a3b8"/></marker>
  </defs>`);

  out.push(`<g id="wcgViewport" transform="translate(${wcgState.panX.toFixed(1)},${wcgState.panY.toFixed(1)}) scale(${wcgState.zoom.toFixed(4)})">`);

  // Responsive Header Legend + Slot Containers
  out.push(`<rect x="${L.legendBox.x}" y="${L.legendBox.y}" width="${L.legendBox.w}" height="${L.legendBox.h}" rx="9" fill="rgba(15,23,42,0.92)" stroke="#263756" stroke-width="1.3"/>`);
  L.legendBox.items.forEach(it => {
    out.push(`<text x="${it.x}" y="${it.y}" fill="${it.color}" font-size="11.8" font-weight="800" font-family="ui-monospace,monospace">${esc(it.text)}</text>`);
  });

  out.push(`<rect x="${L.slot2Box.x}" y="${L.slot2Box.y}" width="${L.slot2Box.w}" height="${L.slot2Box.h}" rx="15" fill="rgba(17,24,39,0.52)" stroke="#263756" stroke-width="1.4" stroke-dasharray="7 5"/>`);
  out.push(`<text x="${L.slot2Box.x + 18}" y="${L.slot2Box.y + 24}" fill="#7dd3fc" font-size="13" font-weight="800" font-family="ui-monospace,monospace">${esc(L.slot2Box.title)}</text>`);
  L.spineConnectors.forEach(sc => {
    out.push(`<path d="M ${sc.x} ${sc.y1} L ${sc.x} ${sc.y2}" stroke="#6366f1" stroke-width="1.8" stroke-dasharray="4 4" fill="none" marker-end="url(#wcg-pipe)" opacity="0.62"/>`);
  });
  if (L.idleShelfBox) {
    out.push(`<rect x="${L.idleShelfBox.x}" y="${L.idleShelfBox.y}" width="${L.idleShelfBox.w}" height="${L.idleShelfBox.h}" rx="12" fill="rgba(9,13,22,0.62)" stroke="#334155" stroke-width="1.2" stroke-dasharray="5 4"/>`);
    out.push(`<text x="${L.idleShelfBox.x + 14}" y="${L.idleShelfBox.y + 20}" fill="#94a3b8" font-size="11" font-weight="700" font-family="ui-monospace,monospace">📦 待命技能架 · IDLE SFs (${L.idleShelfBox.count}) — 點擊任一節點聚焦檢視</text>`);
  }

  // 60Hz Enforcement Bus
  out.push(`<path d="M ${L.bus.x} ${L.bus.top} L ${L.bus.x} ${L.bus.bot}" stroke="#94a3b8" stroke-width="2.8" fill="none" marker-end="url(#wcg-pipe)"/>`);
  out.push(`<rect x="${(L.bus.x - L.bus.pillW / 2).toFixed(1)}" y="${L.bus.top + 27}" width="${L.bus.pillW}" height="28" rx="14" fill="#111827" stroke="#475569" stroke-width="1.3"/>`);
  out.push(`<text x="${L.bus.x}" y="${L.bus.top + 45}" text-anchor="middle" fill="#e2e8f0" font-size="11.6" font-weight="700" font-family="ui-monospace,monospace">${esc(L.bus.text)}</text>`);

  out.push(`<rect x="${L.slot1Box.x}" y="${L.slot1Box.y}" width="${L.slot1Box.w}" height="${L.slot1Box.h}" rx="15" fill="rgba(46,21,25,0.26)" stroke="#7f2b35" stroke-width="1.5"/>`);
  out.push(`<text x="${L.slot1Box.x + 18}" y="${L.slot1Box.y + 25}" fill="#fca5a5" font-size="13" font-weight="800" font-family="ui-monospace,monospace">${esc(L.slot1Box.title)}</text>`);

  // Render Collision-Free Orthogonal/Gutter Edges + Non-Overlapping Pills
  const computedEdges = wcgBuildAllEdgeGeometries(L, nodes, edges, counts, recentReturns);
  computedEdges.forEach(geom => {
    const e = geom.edge;
    let stroke = '#38bdf8', pillBg = '#0d1628', dash = '', marker = 'url(#wcg-call)', cls = '', sw = 2.3;
    if (e.type === 'pipeline') {
      stroke = '#94a3b8'; marker = 'url(#wcg-pipe)'; sw = 2.35;
    } else if (e.type === 'loop') {
      stroke = '#c084fc'; pillBg = '#1b1230'; marker = 'url(#wcg-loop)'; sw = 2.4;
      if (activeSet.has(e.from) || recentLoops.has(e.from)) cls = 'wcg-loop-on';
    } else if (e.type === 'call' || e.type === 'sf_to_sf') {
      if (activeCallPairs.has(`${e.from}->${e.to}`)) cls = 'wcg-call-on';
    } else if (e.type === 'return') {
      stroke = '#34d399'; pillBg = '#09221c'; dash = '6 4'; marker = 'url(#wcg-ret)'; sw = 1.9;
      if (recentReturns.has(`${e.from}->${e.to}`)) cls = 'wcg-ret-flash';
    } else if (e.type === 'gf_to_sf') {
      stroke = '#fbbf24'; pillBg = '#241b0c'; dash = '7 4.5'; marker = 'url(#wcg-fb)'; sw = 1.95;
      if (gf.k3NeedsHotwire) cls = 'wcg-loop-on';
    } else if (e.type === 'gf_to_output') {
      stroke = e.from === 'gf_k6' ? '#22d3ee' : (e.from === 'gf_k3' ? '#34d399' : '#f87171');
      if (e.from !== 'gf_k6' && e.from !== 'gf_k3') dash = '5 3.5';
      marker = 'url(#wcg-pipe)'; sw = e.from === 'gf_k6' ? 2.4 : 1.9;
    }
    out.push(`<g><title>${esc(e.from)} → ${esc(e.to)}: ${esc(e.label || '')}</title>`);
    out.push(`<path d="${geom.d}" fill="none" stroke="${stroke}" stroke-width="${sw}" ${dash ? `stroke-dasharray="${dash}"` : ''} marker-end="${marker}" class="${cls}" opacity="0.93"/>`);
    if (geom.pill) {
      const p = geom.pill;
      out.push(`<rect x="${(p.cx - p.w / 2).toFixed(1)}" y="${(p.cy - p.h / 2).toFixed(1)}" width="${p.w.toFixed(1)}" height="${p.h}" rx="10" fill="${pillBg}" stroke="${stroke}" stroke-width="1.1" opacity="0.96"/>`);
      out.push(`<text x="${p.cx.toFixed(1)}" y="${(p.cy + 3.6).toFixed(1)}" text-anchor="middle" fill="${stroke}" font-size="${e.type === 'return' ? '10.6' : '11.0'}" font-weight="700" font-family="ui-monospace,monospace">${esc(p.text)}</text>`);
    }
    out.push(`</g>`);
  });

  // Render Tier Headers above edges with crisp dark pill backdrops
  L.tierHeaders.forEach(th => {
    const thW = Math.max(136, Math.ceil(th.text.length * 7.6 + 16));
    out.push(`<rect x="${th.x - 6}" y="${th.y - 13}" width="${thW}" height="18" rx="5" fill="rgba(11,15,23,0.90)" stroke="rgba(56,189,248,0.22)" stroke-width="0.9"/>`);
    out.push(`<text x="${th.x}" y="${th.y}" fill="${th.color}" font-size="11.2" font-weight="800" font-family="ui-monospace,monospace">${esc(th.text)}</text>`);
  });

  // Render Nodes with Responsive Card Width & Crisp Fitted Typography
  const nodeMap = {};
  nodes.forEach(n => { nodeMap[n.id] = n; });
  nodes.forEach(n => {
    const pos = WCG_LAYOUT[n.id];
    if (!pos) return;
    const isCompact = Boolean(pos.compact);
    let fill = '#182132', stroke = '#64748b', tag = 'I/O BUS', acc = '#cbd5e1';
    if (n.kind === 'sf') {
      if (n.tier === 'orchestrator') { fill = '#1e1636'; stroke = '#a78bfa'; tag = 'ORCHESTRATOR'; acc = '#c4b5fd'; }
      else if (n.tier === 'domain') { fill = '#102438'; stroke = '#38bdf8'; tag = 'DOMAIN SF'; acc = '#7dd3fc'; }
      else { fill = '#0f2924'; stroke = '#34d399'; tag = 'ATOMIC SF'; acc = '#6ee7b7'; }
    } else if (n.kind === 'gf') {
      if (n.action === 'action_mask') { fill = '#0d2b35'; stroke = '#22d3ee'; tag = 'HARD MASK · 9 STAGES'; acc = '#67e8f9'; }
      else if (n.action === 'emergency_stop') { fill = '#2e1519'; stroke = '#f87171'; tag = 'EMERGENCY STOP'; acc = '#fca5a5'; }
      else { fill = '#2e2412'; stroke = '#fbbf24'; tag = 'FLAG · k3NeedsHotwire'; acc = '#fde68a'; }
    }
    const isLive = activeSet.has(n.id) || (n.id === 'gf_k6' && gf.actionMaskStage && gf.actionMaskStage !== 'none') || (n.id === 'gf_k3' && gf.k3NeedsHotwire);
    const isSel = webSelectedCgNodeId === n.id;
    const cVal = Number(counts[n.id] || 0);
    const fBase = String(n.file || '').split('/').pop();
    const lblTxt = String(n.label || n.id);
    const fittedSz = Math.floor((Math.max(96, pos.w - 24) / Math.max(8, lblTxt.length * 0.62)) * 10) / 10;
    const titleSz = isCompact ? wcgClamp(fittedSz, 10.5, 12.6) : wcgClamp(fittedSz, 11.2, n.kind === 'io' ? 15.4 : 14.8);
    let sub = n.kind === 'sf'
      ? `${fBase}:L${n.line || 1}${(!isCompact && n.stages && n.stages.length) ? ' · ' + n.stages[0] : ''}`
      : (n.kind === 'gf' ? `${fBase}:L${n.line || 1}${n.thresholdSec ? ' · >=' + n.thresholdSec + 's' : ' · 60Hz'}` : '60 Hz Bus');
    const maxSub = Math.max(18, Math.floor((pos.w - 24) / 6.3));
    if (sub.length > maxSub) sub = sub.slice(0, maxSub - 1) + '…';

    const tagY = n.kind === 'io' ? 20 : 21;
    const titleY = isCompact ? 25 : (n.kind === 'io' ? 44 : 48);
    const subY = isCompact ? (pos.h - 10) : (n.kind === 'io' ? (pos.h - 12) : (pos.h - 13));

    out.push(`<g class="wcg-node ${isLive ? 'live-on' : ''} ${isSel ? 'sel' : ''}" transform="translate(${pos.x},${pos.y})" opacity="${isCompact ? '0.84' : '1'}" onclick="selectWebCgNode('${esc(n.id)}')">`);
    out.push(`<rect x="0" y="0" width="${pos.w}" height="${pos.h}" rx="${isCompact ? 9 : 12}" fill="${fill}" stroke="${stroke}" stroke-width="${isCompact ? 1.5 : 1.9}" class="wcg-box"/>`);
    out.push(`<rect x="1" y="1" width="${pos.w - 2}" height="${isCompact ? 3.5 : 4.5}" rx="2" fill="${stroke}" opacity="0.88"/>`);
    if (!isCompact) {
      out.push(`<text x="12" y="${tagY}" fill="${acc}" font-size="10.2" font-weight="800" font-family="ui-monospace,monospace">${esc(tag)}</text>`);
    }
    out.push(`<text x="12" y="${titleY}" fill="#f8fafc" font-size="${titleSz}" font-weight="800" font-family="ui-monospace,monospace">${esc(lblTxt)}</text>`);
    out.push(`<text x="12" y="${subY}" fill="#94a3b8" font-size="${isCompact ? '9.8' : '10.5'}" font-family="ui-monospace,monospace">${esc(sub)}</text>`);
    if (cVal > 0) {
      const cxOff = activeSet.has(n.id) ? pos.w - 116 : pos.w - 58;
      out.push(`<rect x="${cxOff}" y="7" width="50" height="18" rx="9" fill="#1e1636" stroke="#c084fc" stroke-width="1.1"/>`);
      out.push(`<text x="${cxOff + 25}" y="19.5" text-anchor="middle" fill="#e9d5ff" font-size="9.8" font-weight="800" font-family="ui-monospace,monospace">↺×${cVal}</text>`);
    }
    if (activeSet.has(n.id)) {
      out.push(`<rect x="${pos.w - 60}" y="7" width="52" height="18" rx="9" fill="#16a34a"/>`);
      out.push(`<text x="${pos.w - 34}" y="19.5" text-anchor="middle" fill="#ffffff" font-size="9.8" font-weight="900" font-family="ui-monospace,monospace">ACTIVE</text>`);
    }
    out.push(`</g>`);
  });

  out.push(`</g>`);
  svg.innerHTML = out.join('');

  // Selected Node Detail Strip + 1-Click Open in Node Editor
  const detEl = document.getElementById('webCgNodeDetail');
  if (detEl && webSelectedCgNodeId && nodeMap[webSelectedCgNodeId]) {
    const sn = nodeMap[webSelectedCgNodeId];
    const outs = Array.isArray(sn.returnOutcomes) && sn.returnOutcomes.length ? ` · 回傳 outcomes: {${sn.returnOutcomes.slice(0, 5).join(' | ')}}` : '';
    const sts = Array.isArray(sn.stages) && sn.stages.length ? ` · K6 stages: [${sn.stages.join(', ')}]` : '';
    const cCnt = Number(counts[sn.id] || 0);
    detEl.innerHTML = `<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">`
      + `<strong style="color:#fde047;">[${esc(sn.id)}]</strong> <span style="color:#7dd3fc;">${esc(sn.file || '')}:L${esc(sn.line || 1)}</span>`
      + `<span>· 累計呼叫 <b>${cCnt}</b> 次${esc(sts)}${esc(outs)}</span>`
      + `<button type="button" class="v3-ctrl-btn" style="margin-left:auto;padding:2px 8px;font-size:10.5px;border-color:#38bdf8;color:#7dd3fc;" onclick="openWebCgNodeInEditor('${esc(sn.id)}')">🎛️ 在節點編輯器開啟此節點</button>`
      + `</div><div style="color:#94a3b8;margin-top:3px;">${esc(sn.summary || '')}</div>`;
  } else if (detEl && !webSelectedCgNodeId) {
    detEl.innerHTML = `💡 點擊任一 SF / GF 節點檢視詳情與開啟節點編輯器 · 拖曳空白畫布平滑平移 <code>(panX, panY)</code> · 滾輪縮放 · 雙擊空白處或按 <code>🎯 Fit</code> 自動適應視窗。`;
  }

  // Recent CALL / RETURN / LOOP Transition Feed
  const trStrip = document.getElementById('webCgTransitions');
  if (trStrip) {
    if (transitions.length) {
      trStrip.innerHTML = `<span class="mono" style="font-size:11px;color:#94a3b8;font-weight:800;">🔄 即時控制流事件：</span>`
        + transitions.slice(-7).reverse().map(tr => {
            const tp = String(tr.type || 'call').toLowerCase();
            const col = tp === 'return' ? '#34d399' : (tp === 'loop' ? '#c084fc' : '#38bdf8');
            const sym = tp === 'return' ? '◄── RETURN' : (tp === 'loop' ? '↺ LOOP' : 'CALL ──►');
            const rsn = tr.reason ? ` {${esc(tr.reason)}}` : '';
            return `<span class="cg-tr-pill" style="color:${col};border-color:${col}55;">#${esc(tr.step ?? '·')} <b>${sym}</b> ${esc(tr.from || '')}→${esc(tr.to || '')}${rsn}</span>`;
          }).join('');
    } else if (stack.length) {
      trStrip.innerHTML = `<span class="mono" style="font-size:11px;color:#86efac;">⚡ 當前呼叫鏈 (CALL ──►)：<b>${stack.map(esc).join(' ──► ')}</b>${mf.lastTag ? ' · tag=' + esc(mf.lastTag) : ''}</span>`;
    }
  }
}

let lastLampsHash = '';
function renderFsmLamps(d) {
  if (!d || !d.ok) return;
  lastFsmLampsData = d;
  const rm = d.roadmap || {};
  const sp = d.selfPerception || {};
  const mf = d.minimalFSM || {};

  const acM = document.getElementById('acMode');
  const acG = document.getElementById('acGoal');
  const sum = document.getElementById('v3Stage6Summary');
  const fill = document.getElementById('v3Stage6Fill');
  if (acM) acM.textContent = `🗺️ ${d.modelVersion || 'V3.3'} 任務路線圖 & SF/GF Call Graph`;
  if (acG) acG.textContent = `🎯 ${rm.goal || '-'}`;
  if (sum) sum.textContent = `階段 ${rm.currentStageNum || 1}/${rm.totalStages || 6} (${rm.currentStageTitleZh || '-'}) • ${rm.progressPct || 0}% • 倒退 ${rm.stageRegressionCount || 0} 次`;
  if (fill) fill.style.width = `${rm.progressPct || 0}%`;

  const inG = document.getElementById('inGoal');
  if (inG && !goalsLoaded && rm.goal && rm.goal !== '-') { inG.value = rm.goal; goalsLoaded = true; }

  // Self-Perception Location Banner + Honest Speed + Dual-Color GPS + Sync + cv.match + Lease
  if (d.lease) renderPs5LeaseBoard(d.lease);
  const mnServer = d.meaning || {};
  const calSpdRm = mnServer.calibratedSpeed || webComputeCalibratedSpeed(sp);
  const gpsSyncRm = mnServer.gpsAndSync || webComputeGpsAndSync(sp);
  const cvRm = mnServer.cvMatch || {};
  const causalRm = mnServer.causalBanner || {};

  const stackStr = (mf.activeCallStack && mf.activeCallStack.length) ? mf.activeCallStack.join(' → ') : (mf.entrySkill || '-');
  const ownerMap = {
    human_takeover: '🎮 實體手把接管',
    minimal_fsm: `🧩 SF (${stackStr})`,
    v3_policy: '⚡ V3.3 純神經策略',
    idle: '⚪ 待命中'
  };
  const sEl = document.getElementById('rmSelfState');
  const spdEl = document.getElementById('rmSelfSpeed');
  const syncEl = document.getElementById('rmSelfSync');
  const cvEl = document.getElementById('rmSelfCvMatch');
  const ownEl = document.getElementById('rmSelfOwner');
  const qRaw = String(sp.qte || 'none');
  const qZh = WEB_QTE_ZH[qRaw] || qRaw;
  if (sEl) sEl.textContent = `${sp.s1StateZh || '❓ 辨識中'}${qRaw !== 'none' ? ' • ⚡' + qZh : ''}`;
  if (spdEl) spdEl.textContent = `${calSpdRm.shortBadgeZh || calSpdRm.badgeZh || '-'} • ${gpsSyncRm.gpsBadgeZh || '⚪ 無GPS'}`;
  if (syncEl) {
    syncEl.textContent = `小地圖↔3D: ${gpsSyncRm.syncPillZh || '⚪ 無導航'}`;
    syncEl.style.color = gpsSyncRm.syncState === 'aligned' ? '#86efac' : (gpsSyncRm.syncState && gpsSyncRm.syncState.startsWith('pre_turn') ? '#fde047' : '#94a3b8');
  }
  if (cvEl) {
    cvEl.textContent = cvRm.hasProbe
      ? `${cvRm.matched ? '🟢' : '👁️'} cv.match ${cvRm.scorePct}% (NCC ${Number(cvRm.patchNCC || 0).toFixed(2)}, ${Number(cvRm.computeMs || 0).toFixed(2)}ms)`
      : '👁️ cv.match 待命';
    cvEl.style.color = cvRm.matched ? '#86efac' : '#94a3b8';
  }
  if (ownEl) ownEl.textContent = `主控: ${ownerMap[d.controlOwner] || d.controlOwner || '待命'}`;
  const rmWhyH = document.getElementById('rmWhyHeadline');
  const rmWhyS = document.getElementById('rmWhySubline');
  if (rmWhyH && causalRm.headlineZh) rmWhyH.textContent = causalRm.headlineZh;
  if (rmWhyS && causalRm.sublineZh) rmWhyS.textContent = causalRm.sublineZh;

  // Unified 6-Stage Roadmap Cards
  const grid = document.getElementById('rmStageGrid');
  if (grid) {
    const stages = rm.stages || [];
    const rmHtml = stages.map(st => {
      const ico = st.state === 'done' ? '✓' : (st.state === 'active' ? '▶' : '○');
      const led = st.lit ? '<span style="color:#4ade80;">● 進行中</span>' : (st.state === 'done' ? '<span style="color:#67e8f9;">完成</span>' : '<span style="color:#64748b;">待命</span>');
      return `<div class="rm-step ${st.state}" title="${esc(st.id)} (${esc(st.bankKey || '')})">
        <div class="rm-step-top"><span>${ico} S${st.stageNum}</span>${led}</div>
        <div class="rm-step-name">${esc(st.titleZh)}</div>
        <div class="rm-step-key">${esc(st.bankKey || st.id)}</div>
      </div>`;
    }).join('');
    if (grid.dataset.h !== rmHtml) { grid.dataset.h = rmHtml; grid.innerHTML = rmHtml; }
  }

  // Render Live Vector SF/GF Call Graph SVG (↺ LOOP + CALL ──► + ◄── RETURN)
  renderWebCallGraphSVG(d);

  // 12 SF Skill Cards Summary
  const skills = d.skillFsmLamps || [];
  const litSkillCnt = skills.filter(x => x.lit).length;
  const sSum = document.getElementById('skillLampSummary');
  if (sSum) sSum.textContent = `呼叫鏈深度 ${litSkillCnt} / ${skills.length} SF • step #${mf.stepCount || 0}`;
  const sGrid = document.getElementById('skillLampGrid');
  if (sGrid) {
    const shown = activeOnly ? skills.filter(x => x.lit || (x.callCount || 0) > 0) : skills;
    const list = shown.length ? shown : skills;
    const sHtml = list.map(x => {
      const cls = x.lit ? 'lamp-card lit' : ((x.callCount || 0) > 0 ? 'lamp-card armed' : 'lamp-card');
      const loopTag = x.hasSelfLoop ? ' ↺' : '';
      return `<div class="${cls}" title="${esc(x.id)}" onclick="selectWebCgNode('${esc(x.id)}')" style="cursor:pointer;">
        <div class="lamp-top"><span class="lamp-dot"></span><span class="mono" style="font-size:9px;color:#94a3b8;">[${esc((x.tier || 'sf').slice(0, 4).toUpperCase())}${loopTag}]</span><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(x.title)}</span></div>
        <div class="lamp-sub">${esc(x.status || '-')}</div>
      </div>`;
    }).join('');
    if (sGrid.dataset.h !== sHtml) { sGrid.dataset.h = sHtml; sGrid.innerHTML = sHtml; }
  }

  // Slot 1 GF K2–K6 Status Cards
  const guards = d.guardFsmLamps || [];
  const trigCnt = guards.filter(x => x.triggered).length;
  const armedCnt = guards.filter(x => x.armed).length;
  const gSum = document.getElementById('guardLampSummary');
  if (gSum) gSum.textContent = `${trigCnt} 觸發攔截 • ${armedCnt}/${guards.length} 硬性守衛 60Hz 監控中`;
  const gGrid = document.getElementById('guardLampGrid');
  if (gGrid) {
    const shown = activeOnly ? guards.filter(x => x.triggered || x.lit) : guards;
    const list = shown.length ? shown : guards;
    const gHtml = list.map(x => {
      const isDanger = x.triggered && (x.ruleId === 'K2' || x.ruleId === 'K4' || x.ruleId === 'K5');
      const cls = isDanger ? 'lamp-card danger' : (x.triggered ? 'lamp-card trig' : (x.lit ? 'lamp-card lit' : (x.armed ? 'lamp-card armed' : 'lamp-card')));
      return `<div class="${cls}" title="${esc(x.id)}" onclick="selectWebCgNode('${esc(x.id)}')" style="cursor:pointer;">
        <div class="lamp-top"><span class="lamp-dot"></span><span class="mono" style="font-size:9px;color:#22d3ee;">[GF·${esc(x.ruleId || '')}]</span><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(x.title)}</span></div>
        <div class="lamp-sub">${esc(x.status || '-')}</div>
      </div>`;
    }).join('');
    if (gGrid.dataset.h !== gHtml) { gGrid.dataset.h = gHtml; gGrid.innerHTML = gHtml; }
  }
}

async function fetchTabData() {
  if (document.hidden || h264PausedByOcclusion || curTab === 'pad' || curTab === 'models') return;
  try {
    if (curTab === 'tree') {
      const [lmRes, chRes] = await Promise.all([
        fetch('/api/v3/fsm_lamps', { cache: 'no-store' }),
        fetch('/api/chain', { cache: 'no-store' })
      ]);
      if (lmRes.ok) {
        const lm = await lmRes.json();
        const lh = JSON.stringify(lm) + activeOnly;
        if (lh !== lastLampsHash) {
          lastLampsHash = lh;
          const bAct = document.getElementById('bActOnly');
          if (bAct) bAct.className = activeOnly ? 'on' : '';
          renderFsmLamps(lm);
        }
      }
      if (chRes.ok) {
        const cd = await chRes.json();
        const ch = JSON.stringify(cd);
        if (ch !== lastChainHash) {
          lastChainHash = ch;
          lastChainData = cd;
          renderIntentEvents();
        }
      }
    } else if (curTab === 'xpu') {
      await fetchXpuData();
    }
  } catch (_) {}
}

window.addEventListener('resize', () => {
  syncBev3dIframes();
  if (v3OverlayOn && lastV22Data) requestAnimationFrame(() => drawV3VideoOverlay(lastV22Data));
  if (curTab === 'xpu' && lastXpuData) requestAnimationFrame(() => drawXpuCanvas(lastXpuData));
});
window.addEventListener('focus', wakeFromOcclusion);
window.addEventListener('pointerdown', wakeFromOcclusion);
window.addEventListener('pagehide', () => { stopAllVideo(); stopV22ImgLoops(); closeOverlayBitmaps(); });
window.addEventListener('beforeunload', () => { stopAllVideo(); stopV22ImgLoops(); closeOverlayBitmaps(); });
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) wakeFromOcclusion();
  syncVideo();
  syncModelsPoll();
});
document.getElementById('bMode').textContent = streamMode === 'h264' ? '⚡ H.264 60fps' : '🖼️ MJPEG';
syncBev3dIframes();
syncPercOverlayUI();
syncModelsPoll();
loadWebFsmOverrides();
pollLite();
pollPs5Lease();
fetchXpuData(); // xPU Default ON: start collecting & rendering immediately on page load!
fetchTabData();
setInterval(pollLite, 1000);
setInterval(pollLiveVitality1Hz, 1000);
setInterval(pollPs5Lease, 1000);
setInterval(fetchXpuData, 1500);
setInterval(fetchTabData, 1000);
</script>
</body>
</html>
"""


SCOREBOARD_HTML = r"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>PS5 AI Studio — 15-Min Epoch Live Scoreboard</title>
<style>
:root{--bg:#060a14;--card:#0d1526;--card2:#090f1e;--bd:#1e2d48;--txt:#eef4ff;--mut:#94a3b8;--cyan:#22d3ee;--ok:#22c55e;--warn:#facc15;--err:#ef4444;--purple:#c084fc;}
*{box-sizing:border-box;margin:0;padding:0;}
body{background:var(--bg);color:var(--txt);font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","PingFang TC",sans-serif;font-size:13px;line-height:1.45;}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums;}
.wrap{max-width:1320px;margin:0 auto;padding:12px 14px 48px;display:flex;flex-direction:column;gap:10px;}
.topbar{display:flex;flex-wrap:wrap;align-items:center;gap:10px;background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:10px 14px;}
.back-btn{text-decoration:none;background:#132038;border:1px solid #2b426a;color:#bae6fd;border-radius:8px;padding:5px 10px;font-weight:800;font-size:12px;}
.back-btn:hover{background:#1b2d4d;}
.title{font-size:16px;font-weight:900;letter-spacing:.2px;color:#f8fafc;}
.pill{padding:3px 9px;border-radius:999px;font-size:11px;font-weight:800;border:1px solid #293c5e;background:#0a1222;color:#cbd5e1;white-space:nowrap;}
.clock-banner{display:grid;grid-template-columns:1fr auto;gap:12px;align-items:center;background:linear-gradient(135deg,#0c1830,#091224);border:1px solid #28426e;border-radius:12px;padding:12px 16px;}
.clock-badge{display:inline-flex;align-items:center;gap:6px;padding:4px 12px;border-radius:999px;font-size:12px;font-weight:900;}
.clock-badge.run{background:#052e16;border:1px solid #22c55e;color:#86efac;}
.clock-badge.pit{background:#3b2504;border:1px solid #f59e0b;color:#fde68a;}
.clock-time{font-size:34px;font-weight:900;letter-spacing:1px;line-height:1.05;color:#22d3ee;}
.clock-bar{height:7px;background:#09101f;border-radius:999px;overflow:hidden;border:1px solid #1e2d48;margin-top:8px;}
.clock-bar-fill{height:100%;transition:width .4s ease;}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:8px;}
.kpi{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:9px 11px;display:flex;flex-direction:column;gap:3px;}
.kpi .lbl{font-size:10.5px;font-weight:800;color:var(--mut);text-transform:uppercase;letter-spacing:.4px;}
.kpi .val{font-size:22px;font-weight:900;line-height:1.15;}
.kpi .sub{font-size:10.5px;color:#64748b;}
.skill-banner{background:linear-gradient(135deg,#0b1930,#111834);border:1px solid #2b4c7e;border-radius:12px;padding:11px 14px;display:flex;flex-direction:column;gap:8px;}
.skill-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:8px;}
.skill-tile{background:#071021;border:1px solid #1f3559;border-radius:9px;padding:8px 10px;display:flex;flex-direction:column;gap:2px;}
.skill-tile .slbl{font-size:10px;font-weight:800;color:#94a3b8;text-transform:uppercase;letter-spacing:.45px;}
.skill-tile .sval{font-size:20px;font-weight:900;line-height:1.15;color:#e0f2fe;}
.skill-tile .ssub{font-size:10.5px;color:#64748b;}
.sell-badge{display:inline-block;padding:1.5px 5px;border-radius:5px;font-size:10px;font-weight:900;margin-left:3px;vertical-align:middle;}
.sell-badge.long{background:#052e16;border:1px solid #22c55e;color:#86efac;}
.sell-badge.short{background:#3b2504;border:1px solid #f59e0b;color:#fde68a;}
.sell-badge.audit{background:#172554;border:1px solid #38bdf8;color:#bae6fd;}
.card{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:12px 14px;display:flex;flex-direction:column;gap:8px;}
.card-hd{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;}
.card-title{font-size:13px;font-weight:900;color:#7dd3fc;}
.chart-box{width:100%;background:#070c17;border:1px solid #1c2a44;border-radius:9px;padding:6px;position:relative;}
svg.chart-svg{width:100%;display:block;}
.checklist{display:grid;grid-template-columns:repeat(7,1fr);gap:6px;}
@media (max-width:820px){.checklist{grid-template-columns:repeat(4,1fr);}}
.chk-step{background:#09101f;border:1px solid #1e2d48;border-radius:9px;padding:8px 6px;text-align:center;display:flex;flex-direction:column;gap:3px;position:relative;}
.chk-step.done{background:#062519;border-color:#22c55e;color:#bbf7d0;}
.chk-step.active{background:#0c233a;border-color:#38bdf8;box-shadow:0 0 12px rgba(56,189,248,.22);}
.chk-step .st-num{font-size:10px;color:#64748b;font-weight:800;}
.chk-step.done .st-num{color:#4ade80;}
.chk-step .st-lbl{font-size:12px;font-weight:900;}
.chk-step .st-meta{font-size:10px;color:#94a3b8;}
.two-col{display:grid;grid-template-columns:1fr 1fr;gap:10px;}
@media (max-width:860px){.two-col{grid-template-columns:1fr;}}
.bd-row{display:grid;grid-template-columns:155px 1fr 62px;align-items:center;gap:8px;padding:4px 0;border-bottom:1px solid #132036;font-size:11.5px;}
.bd-track{height:8px;background:#08101f;border-radius:999px;overflow:hidden;border:1px solid #1b2a44;}
.bd-fill{height:100%;border-radius:999px;}
.ev-log{max-height:210px;overflow-y:auto;display:flex;flex-direction:column;gap:5px;}
.ev-item{display:flex;align-items:center;gap:8px;background:#09101f;border:1px solid #1c2a44;border-radius:7px;padding:5px 8px;font-size:11.5px;}
.ev-item.inc{border-color:#7f1d1d;background:#1f0d13;}
.tbl-wrap{overflow-x:auto;}
table{width:100%;border-collapse:collapse;font-size:11.5px;}
th,td{padding:7px 8px;text-align:right;border-bottom:1px solid #16233a;white-space:nowrap;}
th{color:#94a3b8;font-weight:800;background:#09101f;position:sticky;top:0;}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2),th:last-child,td:last-child{text-align:left;}
tr:hover td{background:#101c33;}
a.chart-link{color:#38bdf8;text-decoration:none;font-weight:800;}
a.chart-link:hover{text-decoration:underline;}
.clip-cell{display:flex;flex-wrap:wrap;gap:4px;align-items:center;}
.clip-pill{display:inline-flex;align-items:center;gap:4px;padding:2.5px 7px;border-radius:6px;font-size:11px;font-weight:800;text-decoration:none;cursor:pointer;border:1px solid #2b426a;background:#0b172c;color:#e0f2fe;white-space:nowrap;}
.clip-pill.gold{background:#062519;border-color:#22c55e;color:#bbf7d0;}
.clip-pill.evid{background:#291907;border-color:#f59e0b;color:#fde68a;}
.clip-pill:hover{filter:brightness(1.18);}
.clip-sub{font-size:10px;padding:2px 5px;border-radius:5px;border:1px solid #334155;background:#0a1222;color:#93c5fd;text-decoration:none;font-weight:800;}
.clip-sub:hover{background:#172554;color:#e0f2fe;}
.vmodal-bg{position:fixed;inset:0;background:rgba(2,6,15,.86);backdrop-filter:blur(5px);display:none;align-items:center;justify-content:center;z-index:1100;padding:14px;}
.vmodal-bg.open{display:flex;}
.vmodal{width:min(960px,96vw);background:#0c1426;border:1px solid #2d4670;border-radius:14px;padding:12px 14px;display:flex;flex-direction:column;gap:9px;box-shadow:0 24px 60px rgba(0,0,0,.65);}
.vmodal-hd{display:flex;align-items:center;gap:10px;}
.vmodal video{width:100%;max-height:72vh;background:#000;border-radius:9px;border:1px solid #1e2d48;}
/* Interactive Epoch Trend Strip + Inline Insights + Swipeable PNG Lightbox Carousel */
.trend-strip{display:flex;align-items:flex-end;gap:3px;height:86px;padding:8px 6px 4px;background:#070c17;border:1px solid #1c2a44;border-radius:9px;overflow-x:auto;}
.tbar-col{flex:1 0 11px;min-width:11px;max-width:22px;height:100%;display:flex;flex-direction:column;justify-content:flex-end;align-items:center;gap:2px;cursor:pointer;border:none;background:transparent;padding:0;position:relative;}
.tbar-col:hover .tbar-fill{filter:brightness(1.3);transform:scaleY(1.04);}
.tbar-fill{width:100%;border-radius:3px 3px 1px 1px;min-height:4px;transition:transform .12s ease,filter .12s ease;}
.tbar-lbl{font-size:8.5px;color:#64748b;line-height:1;font-weight:700;}
.tbar-col:hover .tbar-lbl{color:#e2e8f0;}
.ins-cell{display:flex;flex-direction:column;gap:3px;max-width:290px;white-space:normal;}
.ins-pill{display:inline-block;font-size:10.5px;line-height:1.3;padding:2px 6px;border-radius:5px;background:#0b172b;border:1px solid #1f3354;color:#cbd5e1;font-weight:600;}
.ins-pill.first{color:#e0f2fe;border-color:#2c4d7a;background:#0e203b;}
.ep-open-btn{background:transparent;border:none;color:inherit;cursor:pointer;padding:0;font:inherit;display:inline-flex;align-items:center;gap:4px;text-align:left;}
.ep-open-btn:hover{color:#38bdf8;text-decoration:underline;}
.chart-open-btn{background:#0b1e36;border:1px solid #2b507e;color:#7dd3fc;border-radius:6px;padding:3px 7px;font-size:11px;font-weight:800;cursor:pointer;white-space:nowrap;}
.chart-open-btn:hover{background:#123055;color:#e0f2fe;border-color:#38bdf8;}
.gallery-launch-btn{background:linear-gradient(135deg,#0c3657,#1c2356);border:1px solid #38bdf8;color:#e0f2fe;border-radius:8px;padding:4px 10px;font-size:11.5px;font-weight:800;cursor:pointer;white-space:nowrap;}
.gallery-launch-btn:hover{filter:brightness(1.16);}
.elb-bg{position:fixed;inset:0;background:rgba(3,7,18,.9);backdrop-filter:blur(7px);display:none;align-items:center;justify-content:center;z-index:1000;padding:10px;}
.elb-bg.open{display:flex;}
.elb{width:min(1180px,97vw);max-height:95vh;overflow-y:auto;background:#0b1324;border:1px solid #2c4673;border-radius:16px;padding:12px 14px;display:flex;flex-direction:column;gap:9px;box-shadow:0 28px 70px rgba(0,0,0,.78);}
.elb-hd{display:flex;flex-wrap:wrap;align-items:center;gap:8px;}
.elb-title{font-size:15px;font-weight:900;color:#f8fafc;}
.elb-select{background:#091122;color:#e2e8f0;border:1px solid #2b426a;border-radius:7px;padding:3px 7px;font-size:11.5px;font-weight:800;cursor:pointer;}
.elb-kpis{display:flex;flex-wrap:wrap;gap:6px;align-items:center;}
.elb-kpi{padding:3px 8px;border-radius:7px;background:#081020;border:1px solid #1d2f4e;font-size:11px;font-weight:800;color:#cbd5e1;white-space:nowrap;}
.elb-stage{position:relative;background:#050912;border:1px solid #1d2e4c;border-radius:11px;overflow:hidden;display:flex;align-items:center;justify-content:center;min-height:240px;touch-action:pan-y;user-select:none;cursor:grab;}
.elb-stage.dragging{cursor:grabbing;}
.elb-img{max-width:100%;max-height:56vh;width:auto;height:auto;display:block;object-fit:contain;pointer-events:none;transition:transform .16s ease,opacity .16s ease;}
.elb-nav{position:absolute;top:50%;transform:translateY(-50%);background:rgba(9,16,32,.82);border:1px solid #335280;color:#e0f2fe;border-radius:999px;padding:8px 13px;font-size:13px;font-weight:900;cursor:pointer;backdrop-filter:blur(4px);z-index:3;}
.elb-nav:hover:not(:disabled){background:#143054;border-color:#38bdf8;}
.elb-nav:disabled{opacity:.28;cursor:not-allowed;}
.elb-nav.prev{left:10px;}
.elb-nav.next{right:10px;}
@media (max-width:680px){.elb-nav{display:none;}}
.elb-mob-nav{display:flex;align-items:center;justify-content:space-between;gap:8px;}
.elb-btn{background:#11223d;border:1px solid #2d4c7c;color:#e0f2fe;border-radius:8px;padding:5px 12px;font-size:12px;font-weight:800;cursor:pointer;}
.elb-btn:hover:not(:disabled){background:#19345d;border-color:#38bdf8;}
.elb-btn:disabled{opacity:.35;cursor:not-allowed;}
.elb-insights{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:6px;}
.elb-ins-card{background:linear-gradient(135deg,#0d1c34,#091426);border:1px solid #24406b;border-radius:9px;padding:7px 10px;font-size:12px;font-weight:700;color:#e0f2fe;display:flex;align-items:flex-start;gap:6px;}
.elb-clips{display:flex;flex-wrap:wrap;align-items:center;gap:6px;padding-top:2px;}
.elb-scrub{display:flex;align-items:flex-end;gap:2px;height:36px;padding:4px 6px;background:#070c17;border:1px solid #192842;border-radius:8px;overflow-x:auto;}
.elb-sbar{flex:1 0 7px;min-width:7px;max-width:16px;border-radius:2px 2px 0 0;cursor:pointer;border:none;padding:0;opacity:.62;transition:opacity .12s,transform .12s;}
.elb-sbar:hover{opacity:.95;}
.elb-sbar.active{opacity:1;outline:2px solid #f8fafc;outline-offset:1px;transform:scaleY(1.06);}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <a class="back-btn" href="/">← 主控制台</a>
    <a class="back-btn" href="/bev3d" style="background:linear-gradient(135deg,#0c4a6e,#164e63);border-color:#22d3ee;color:#cffafe;">🧊 BEV 3D ↗</a>
    <a class="back-btn" href="/hfsm" style="background:linear-gradient(135deg,#064e3b,#0e7490);border-color:#2dd4bf;color:#ccfbf1;">🧭 狀態機流程圖 ↗</a>
    <a class="back-btn" href="/sharp3d" style="background:linear-gradient(135deg,#064e3b,#0f172a);border-color:#34d399;color:#d1fae5;">✨ SHARP 3D ↗</a>
    <span class="title">🏆 PS5 AI Studio · 30-Minute Epoch Live Scoreboard</span>
    <span class="pill mono" id="pUpstream">⚪ 連線讀取中...</span>
    <span class="pill mono" id="pEpochState">IDLE</span>
    <span class="pill mono" id="pSrvTime" style="margin-left:auto;">--:--:--</span>
  </div>

  <!-- Live 30-Min Countdown Clock (25m RUN / 5m PIT) -->
  <div class="clock-banner">
    <div>
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;">
        <span class="clock-badge run" id="clkBadge">🟢 RUN 00–25m</span>
        <span class="mono" id="clkSlot" style="color:#cbd5e1;font-weight:800;">Epoch 1 / 48</span>
        <span class="mono" id="clkMeta" style="color:#94a3b8;font-size:11px;">25m Live Track Run + 5m F1 Pit Stop</span>
      </div>
      <div class="clock-bar"><div class="clock-bar-fill" id="clkBarFill" style="width:0%;background:#22c55e;"></div></div>
    </div>
    <div style="text-align:right;">
      <div style="font-size:10px;color:#94a3b8;font-weight:800;letter-spacing:.6px;" id="clkRemLbl">PHASE REMAINING</div>
      <div class="clock-time mono" id="clkCountdown">25:00</div>
    </div>
  </div>

  <!-- 5-Epoch Rolling Capability Trend Strip (Scoreboard V2 Skill Separation) -->
  <div class="skill-banner">
    <div class="card-hd">
      <span class="card-title" style="color:#93c5fd;">🧭 5-Epoch Rolling Driving Skill Trend (Scoreboard V2 — True Capability vs Luck)</span>
      <span class="pill mono" id="r5WindowPill" style="color:#7dd3fc;">Window: --</span>
    </div>
    <div class="skill-grid">
      <div class="skill-tile"><span class="slbl">Avg Δdist Closed</span><span class="sval mono" id="r5Dist" style="color:#22d3ee;">--</span><span class="ssub mono" id="r5DistSub">km / epoch toward shop</span></div>
      <div class="skill-tile"><span class="slbl">Crashes / Min</span><span class="sval mono" id="r5Crash" style="color:#4ade80;">--</span><span class="ssub mono">audio impact / scrape</span></div>
      <div class="skill-tile"><span class="slbl">Wobble (Flips/s)</span><span class="sval mono" id="r5Flips" style="color:#38bdf8;">--</span><span class="ssub mono">vehicle ±0.12 steer flips</span></div>
      <div class="skill-tile"><span class="slbl">Avg Cruise Speed</span><span class="sval mono" id="r5Speed" style="color:#c084fc;">--</span><span class="ssub mono" id="r5SpeedSub">corridor / evade egoSpeed</span></div>
      <div class="skill-tile"><span class="slbl">&ge;1km Sells (5-Ep)</span><span class="sval mono" id="r5Sells1k" style="color:#facc15;">0</span><span class="ssub mono" id="r5SellsSub">all-time ≥1km: 0 · verified: 0</span></div>
      <div class="skill-tile"><span class="slbl">Avg Q_drive</span><span class="sval mono" id="r5QDrive" style="color:#4ade80;">--</span><span class="ssub mono" id="r5CtxSub">5-ep Avg S: -- · U_eff: --</span></div>
    </div>
  </div>

  <!-- Hero KPI Strip -->
  <div class="kpi-grid">
    <div class="kpi"><span class="lbl">Cumulative S(t)</span><span class="val mono" id="kS" style="color:#22c55e;">0.0</span><span class="sub mono" id="kPeak">Peak 0.0</span></div>
    <div class="kpi"><span class="lbl">Momentum dS/dt</span><span class="val mono" id="kDS" style="color:#22d3ee;">+0.00/s</span><span class="sub mono" id="kDSRaw">raw +0.00/s</span></div>
    <div class="kpi"><span class="lbl">Base Value B(t)</span><span class="val mono" id="kB" style="color:#38bdf8;">0.0</span><span class="sub mono" id="kBSub">Δdist 0.00km</span></div>
    <div class="kpi"><span class="lbl">Survival Mult A(t)</span><span class="val mono" id="kA" style="color:#4ade80;">5.00x</span><span class="sub mono" id="kTdead">T_dead 0.00m</span></div>
    <div class="kpi"><span class="lbl">Quality Q_drive</span><span class="val mono" id="kQDrive" style="color:#38bdf8;">1.00x</span><span class="sub mono" id="kQSub">crash 0.0/m • flip 0.00/s</span></div>
    <div class="kpi"><span class="lbl">Combo M_combo</span><span class="val mono" id="kCombo" style="color:#c084fc;">1.00x</span><span class="sub mono" id="kStreak">streak 0</span></div>
    <div class="kpi"><span class="lbl">Effective Util U_eff</span><span class="val mono" id="kUeff" style="color:#22d3ee;">0.0%</span><span class="sub mono" id="kDrv">drv 0s • gps 0s</span></div>
    <div class="kpi"><span class="lbl">Cars Sold</span><span class="val mono" id="kSells" style="color:#facc15;">0</span><span class="sub mono" id="kMileSub">≥1km: 0 • &lt;1km: 0</span></div>
  </div>

  <!-- Live BEV 3D Voxel Embedded Panel (Expanded & Immediately Visible Near Top!) -->
  <div class="card" id="sbBev3dCard">
    <div class="card-hd">
      <span class="card-title" style="color:#67e8f9;">🧊 3D Occupancy Voxel (64×112×8 · SharpDepth V2 + FlashOcc V4)</span>
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <button type="button" class="chart-open-btn" id="sbBev3dToggleBtn" onclick="toggleSbBev3d()">▾ 收合面板</button>
        <a class="gallery-launch-btn" href="/bev3d" style="text-decoration:none;border-color:#22d3ee;color:#cffafe;">⛶ 全螢幕開啟 /bev3d ↗</a>
      </div>
    </div>
    <div id="sbBev3dBody" style="display:block;">
      <iframe id="sbBev3dFrame" src="/bev3d?embed=1" title="Live BEV 3D Voxel Viewer" style="width:100%;height:460px;border:1px solid #1d3557;border-radius:10px;background:#060b14;display:block;"></iframe>
    </div>
  </div>

  <!-- 7-Step Milestone Checklist -->
  <div class="card">
    <div class="card-hd">
      <span class="card-title">🎯 End-to-End Mission Milestone Checklist (Find Car → Steal → Ignite/Seat → GPS → Drive → Enter Garage → Sell)</span>
      <span class="pill mono" id="pTopFail" style="color:#86efac;">Top Failure: none</span>
    </div>
    <div class="checklist" id="checklistRow"></div>
  </div>

  <!-- Live SVG Cumulative S(t) Line -->
  <div class="card">
    <div class="card-hd">
      <span class="card-title">📈 Live 10-Min Cumulative Score V2 Curve S(t) = A(t)·B(t)·M_combo·Q_drive − 400·max(0, T_dead−5)²</span>
      <span class="mono" id="sCurveMeta" style="font-size:11px;color:#94a3b8;">1 Hz live feed</span>
    </div>
    <div class="chart-box">
      <svg class="chart-svg" id="svgScore" viewBox="0 0 1160 250" preserveAspectRatio="none"></svg>
    </div>
  </div>

  <!-- Live SVG Derivative Momentum Bars dS/dt -->
  <div class="card">
    <div class="card-hd">
      <span class="card-title">⚡ Live Derivative Momentum Bars dS/dt (EMA 0.70/0.30 — Green Progress / Red Bleeding)</span>
      <span class="mono" id="dsCurveMeta" style="font-size:11px;color:#94a3b8;">0.0/s</span>
    </div>
    <div class="chart-box">
      <svg class="chart-svg" id="svgDeriv" viewBox="0 0 1160 155" preserveAspectRatio="none"></svg>
    </div>
  </div>

  <!-- T_dead Breakdown + Milestone Event Log -->
  <div class="two-col">
    <div class="card">
      <div class="card-hd">
        <span class="card-title">🛡️ Honest T_dead(t) Breakdown (Zero-Cheating Audit)</span>
        <span class="mono" id="bdTotal" style="font-size:11px;color:#facc15;">0.0s (0.00 min)</span>
      </div>
      <div id="deadBreakdownBox"></div>
    </div>
    <div class="card">
      <div class="card-hd">
        <span class="card-title">🏁 Verified Milestones &amp; Incident Log</span>
        <span class="mono" id="evCount" style="font-size:11px;color:#94a3b8;">0 events</span>
      </div>
      <div class="ev-log" id="eventLogBox">
        <div class="mono" style="color:#64748b;padding:8px;">Waiting for Epoch 1 live events...</div>
      </div>
    </div>
  </div>

  <!-- Interactive Multi-Epoch Score Trend & Chart Gallery Launcher -->
  <div class="card">
    <div class="card-hd">
      <span class="card-title">🖼️ 歷屆 Epoch 走勢與圖表輪播（點擊任意柱狀或下方 PNG 即可左右滑動檢視全部）</span>
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <button type="button" class="gallery-launch-btn" id="btnOpenGallery" onclick="openLatestLightbox()">🖼️ 滑動檢視全部圖表</button>
        <span class="mono" id="trendMeta" style="font-size:11px;color:#94a3b8;">← / → 鍵盤 • 手勢滑動</span>
      </div>
    </div>
    <div class="trend-strip" id="epochTrendStrip">
      <div class="mono" style="color:#64748b;padding:12px;">Loading epoch trend bars...</div>
    </div>
  </div>

  <!-- Epoch History Table (Epoch 1..96) -->
  <div class="card">
    <div class="card-hd">
      <span class="card-title">📊 Epoch History Table (24-Hr Sprint · Epoch 1..96)</span>
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <a id="driveLibLink" class="chart-link mono" href="#" target="_blank" style="display:none;font-size:11px;color:#86efac;">📁 Drive 30FPS 影片庫 ↗</a>
        <span class="mono" id="histSummary" style="font-size:11px;color:#94a3b8;">0 completed epochs</span>
      </div>
    </div>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr>
            <th>Epoch</th><th>Window</th><th>Final S(t)</th><th>Peak S(t)</th><th>B(t)</th><th>T_dead</th><th>A(t)</th><th>U_eff</th><th>V2 Quality</th><th>Sells</th><th>重點結論 (Insights)</th><th>精選影片 (Featured Clips)</th><th>Chart</th>
          </tr>
        </thead>
        <tbody class="mono" id="histTbody">
          <tr><td colspan="13" style="text-align:center;color:#64748b;padding:16px;">No finalized epochs yet — ready for Epoch 1 launch!</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</div>

<!-- Interactive Swipeable Epoch PNG Lightbox Carousel -->
<div class="elb-bg" id="epochLightbox" onclick="if(event.target===this)closeEpochLightbox()">
  <div class="elb">
    <div class="elb-hd">
      <span class="elb-title mono" id="elbTitle">E-- · --:--–--:--</span>
      <span class="pill mono" id="elbCounter">0 / 0</span>
      <select class="elb-select mono" id="elbSelect" onchange="jumpEpochLightbox(Number(this.value))" aria-label="Jump to Epoch"></select>
      <a class="clip-sub mono" id="elbRawLink" href="#" target="_blank" style="margin-left:auto;display:none;">🖼️ 原圖 ↗</a>
      <a class="clip-sub mono" id="elbDriveChart" href="#" target="_blank" style="display:none;">☁️ Drive PNG ↗</a>
      <button type="button" class="elb-btn" onclick="closeEpochLightbox()">✕ 關閉</button>
    </div>
    <div class="elb-kpis mono" id="elbKpis"></div>
    <div class="elb-stage" id="elbStage">
      <button type="button" class="elb-nav prev" id="elbPrevFloat" onclick="stepEpochLightbox(-1)">◀ 上一輪</button>
      <img class="elb-img" id="elbImg" alt="Epoch Scoreboard Chart" draggable="false"/>
      <div class="mono" id="elbEmpty" style="display:none;color:#64748b;padding:28px;">此輪尚無 PNG 圖表</div>
      <button type="button" class="elb-nav next" id="elbNextFloat" onclick="stepEpochLightbox(1)">下一輪 ▶</button>
    </div>
    <div class="elb-mob-nav">
      <button type="button" class="elb-btn" id="elbPrevBtn" onclick="stepEpochLightbox(-1)">◀ 上一輪</button>
      <span class="mono" id="elbSwipeHint" style="font-size:11px;color:#94a3b8;">左右滑動 / 拖曳 / 鍵盤 ← → 切換 · Esc 關閉</span>
      <button type="button" class="elb-btn" id="elbNextBtn" onclick="stepEpochLightbox(1)">下一輪 ▶</button>
    </div>
    <div class="elb-insights" id="elbInsights"></div>
    <div class="elb-clips" id="elbClips"></div>
    <div class="elb-scrub" id="elbScrub"></div>
  </div>
</div>

<!-- Instant Local 30FPS MP4 Preview Modal -->
<div class="vmodal-bg" id="clipModal" onclick="if(event.target===this)closeClipModal()">
  <div class="vmodal">
    <div class="vmodal-hd">
      <span id="clipModalTitle" style="font-weight:900;color:#e0f2fe;font-size:13.5px;">🎬 Featured Clip</span>
      <a id="clipModalDrive" class="clip-sub mono" href="#" target="_blank" style="margin-left:auto;display:none;">☁️ Google Drive ↗</a>
      <button type="button" onclick="closeClipModal()" style="background:#1e293b;color:#f8fafc;border:1px solid #475569;border-radius:7px;padding:4px 10px;font-weight:800;cursor:pointer;">✕ 關閉</button>
    </div>
    <video id="clipModalVideo" controls playsinline preload="metadata"></video>
  </div>
</div>

<script>
const DEFAULT_CHECKLIST = [
  {id:'find_car', label:'Find Car', done:false, active:false, tsSec:null, count:0},
  {id:'steal', label:'Steal', done:false, active:false, tsSec:null, count:0},
  {id:'ignite_seat', label:'Ignite/Seat', done:false, active:false, tsSec:null, count:0},
  {id:'gps', label:'GPS', done:false, active:false, tsSec:null, count:0},
  {id:'drive', label:'Drive', done:false, active:false, tsSec:null, count:0},
  {id:'enter_garage', label:'Enter Garage', done:false, active:false, tsSec:null, count:0},
  {id:'sell', label:'Sell', done:false, active:false, tsSec:null, count:0},
];

function fmtMMSS(sec){
  const s = Math.max(0, Math.floor(sec || 0));
  return String(Math.floor(s / 60)).padStart(2,'0') + ':' + String(s % 60).padStart(2,'0');
}
function esc(s){
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function renderScoreSvg(series, milestones, durSec){
  const svg = document.getElementById('svgScore');
  const W = 1160, H = 250, x0 = 62, x1 = W - 18, y0 = 16, y1 = H - 24;
  const pw = x1 - x0, ph = y1 - y0;
  const maxT = Math.max(durSec || 1500, series.length ? series[series.length - 1].t : 60, 10);
  const vals = series.length ? series.map(p => Number(p.S) || 0) : [0];
  let sMin = Math.min(0, ...vals), sMax = Math.max(100, Math.max(...vals) * 1.12);
  if (sMax - sMin < 1) sMax = sMin + 100;
  const sx = t => x0 + Math.max(0, Math.min(1, t / maxT)) * pw;
  const sy = v => y1 - Math.max(0, Math.min(1, (v - sMin) / (sMax - sMin))) * ph;
  const yZero = sy(0);

  let out = `<defs><linearGradient id="sGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#22d3ee" stop-opacity="0.34"/><stop offset="100%" stop-color="#22d3ee" stop-opacity="0.02"/></linearGradient></defs>`;
  for (let i = 0; i <= 4; i++){
    const v = sMin + (sMax - sMin) * (i / 4);
    const yy = sy(v).toFixed(1);
    out += `<line x1="${x0}" y1="${yy}" x2="${x1}" y2="${yy}" stroke="#1b2a44" stroke-width="1"/>`;
    out += `<text x="${x0 - 6}" y="${Number(yy) + 4}" text-anchor="end" fill="#64748b" font-family="ui-monospace,monospace" font-size="11">${Math.round(v)}</text>`;
  }
  const stepT = maxT >= 180 ? 60 : Math.max(10, Math.round(maxT / 6));
  for (let t = 0; t <= maxT + 0.1; t += stepT){
    const xx = sx(t).toFixed(1);
    out += `<line x1="${xx}" y1="${y0}" x2="${xx}" y2="${y1}" stroke="#16233a" stroke-width="1"/>`;
    out += `<text x="${xx}" y="${H - 6}" text-anchor="middle" fill="#64748b" font-family="ui-monospace,monospace" font-size="11">${fmtMMSS(t)}</text>`;
  }
  out += `<line x1="${x0}" y1="${yZero.toFixed(1)}" x2="${x1}" y2="${yZero.toFixed(1)}" stroke="#475569" stroke-dasharray="4 4" stroke-width="1.2"/>`;

  if (series.length >= 2){
    const pts = series.map(p => `${sx(p.t).toFixed(1)},${sy(p.S).toFixed(1)}`);
    const area = `M ${sx(series[0].t).toFixed(1)},${yZero.toFixed(1)} L ${pts.join(' L ')} L ${sx(series[series.length - 1].t).toFixed(1)},${yZero.toFixed(1)} Z`;
    const line = `M ${pts.join(' L ')}`;
    out += `<path d="${area}" fill="url(#sGrad)"/>`;
    out += `<path d="${line}" fill="none" stroke="rgba(34,211,238,0.28)" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>`;
    out += `<path d="${line}" fill="none" stroke="#22d3ee" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>`;
    const last = series[series.length - 1];
    out += `<circle cx="${sx(last.t).toFixed(1)}" cy="${sy(last.S).toFixed(1)}" r="4.5" fill="${last.S >= 0 ? '#22c55e' : '#ef4444'}" stroke="#ffffff" stroke-width="1.5"/>`;
  } else {
    out += `<text x="${(x0 + x1) / 2}" y="${(y0 + y1) / 2}" text-anchor="middle" fill="#475569" font-family="ui-monospace,monospace" font-size="13">Standby — Live S(t) curve streams at 1 Hz once Epoch starts</text>`;
  }

  const colMap = {car_stolen:'#38bdf8', ignite_or_seat:'#c084fc', waypoint_set:'#22d3ee', survival_escape:'#4ade80', car_sold:'#facc15', hotfix_patch:'#f472b6', incident_busted:'#f87171', incident_respawn:'#f87171', incident_wall_pin:'#f87171', incident_idle_cutscene:'#f87171', incident_pingpong_stall:'#f87171', incident_no_disp:'#f87171', incident_approach_trap:'#f87171', incident_tri_leak:'#f87171'};
  (milestones || []).forEach(m => {
    const mx = sx(Number(m.t) || 0).toFixed(1);
    const my = sy(Number(m.scoreAtEvent) || 0).toFixed(1);
    const col = colMap[m.kind] || (m.isIncident ? '#f87171' : '#facc15');
    if (m.kind === 'hotfix_patch'){
      out += `<line x1="${mx}" y1="${y0}" x2="${mx}" y2="${y1}" stroke="#f472b6" stroke-dasharray="5 4" stroke-width="1.8"/>`;
      out += `<rect x="${(Number(mx) - 22).toFixed(1)}" y="${y0 + 2}" width="44" height="15" rx="3" fill="#2a0a1e" stroke="#f472b6" stroke-width="1"/>`;
      out += `<text x="${mx}" y="${y0 + 13}" text-anchor="middle" fill="#f472b6" font-family="ui-monospace,monospace" font-size="9.5" font-weight="800">PATCH</text>`;
      out += `<circle cx="${mx}" cy="${my}" r="4.5" fill="#f472b6" stroke="#ffffff" stroke-width="1.3"><title>${esc(m.label)} @ ${fmtMMSS(m.t)} (${esc(m.detail)})</title></circle>`;
    } else {
      out += `<line x1="${mx}" y1="${my}" x2="${mx}" y2="${y0 + 12}" stroke="${col}" stroke-opacity="0.45" stroke-width="1"/>`;
      out += `<circle cx="${mx}" cy="${my}" r="4.5" fill="${col}" stroke="#060a14" stroke-width="1.4"><title>${esc(m.label)} @ ${fmtMMSS(m.t)} (${esc(m.detail)})</title></circle>`;
    }
  });
  svg.innerHTML = out;
}

function renderDerivSvg(series, durSec, milestones){
  const svg = document.getElementById('svgDeriv');
  const W = 1160, H = 155, x0 = 62, x1 = W - 18, y0 = 12, y1 = H - 20;
  const pw = x1 - x0, ph = y1 - y0, yMid = y0 + ph / 2;
  const maxT = Math.max(durSec || 1500, series.length ? series[series.length - 1].t : 60, 10);
  const dsVals = series.length ? series.map(p => Number(p.dS) || 0) : [0];
  const maxAbs = Math.max(5, Math.max(...dsVals.map(v => Math.abs(v))) * 1.15);
  const sx = t => x0 + Math.max(0, Math.min(1, t / maxT)) * pw;

  let out = `<line x1="${x0}" y1="${y0}" x2="${x1}" y2="${y0}" stroke="#16233a" stroke-width="1"/>`;
  out += `<line x1="${x0}" y1="${yMid.toFixed(1)}" x2="${x1}" y2="${yMid.toFixed(1)}" stroke="#475569" stroke-width="1.2"/>`;
  out += `<line x1="${x0}" y1="${y1}" x2="${x1}" y2="${y1}" stroke="#16233a" stroke-width="1"/>`;
  out += `<text x="${x0 - 6}" y="${y0 + 9}" text-anchor="end" fill="#4ade80" font-family="ui-monospace,monospace" font-size="10.5">+${maxAbs.toFixed(1)}</text>`;
  out += `<text x="${x0 - 6}" y="${yMid + 4}" text-anchor="end" fill="#64748b" font-family="ui-monospace,monospace" font-size="10.5">0.0</text>`;
  out += `<text x="${x0 - 6}" y="${y1}" text-anchor="end" fill="#f87171" font-family="ui-monospace,monospace" font-size="10.5">-${maxAbs.toFixed(1)}</text>`;

  if (series.length){
    const bw = Math.max(2, Math.min(12, (pw / Math.max(series.length, 30)) * 0.78));
    series.forEach(p => {
      const dv = Number(p.dS) || 0;
      const bh = Math.min(1, Math.abs(dv) / maxAbs) * (ph / 2 - 2);
      const x = sx(p.t) - bw / 2;
      if (dv >= 0){
        out += `<rect x="${x.toFixed(1)}" y="${(yMid - bh).toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(1, bh).toFixed(1)}" fill="#22c55e" fill-opacity="0.86"/>`;
      } else {
        out += `<rect x="${x.toFixed(1)}" y="${yMid.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(1, bh).toFixed(1)}" fill="#ef4444" fill-opacity="0.88"/>`;
      }
    });
  } else {
    out += `<text x="${(x0 + x1) / 2}" y="${yMid + 4}" text-anchor="middle" fill="#475569" font-family="ui-monospace,monospace" font-size="12">Momentum bars render at 1 Hz during active Epoch</text>`;
  }
  (milestones || []).forEach(m => {
    if (m.kind === 'hotfix_patch'){
      const mx = sx(Number(m.t) || 0).toFixed(1);
      out += `<line x1="${mx}" y1="${y0}" x2="${mx}" y2="${y1}" stroke="#f472b6" stroke-dasharray="5 4" stroke-width="1.6"/>`;
    }
  });
  svg.innerHTML = out;
}

function renderChecklist(list){
  const items = (list && list.length) ? list : DEFAULT_CHECKLIST;
  document.getElementById('checklistRow').innerHTML = items.map((it, idx) => {
    const cls = it.done ? 'chk-step done' : (it.active ? 'chk-step active' : 'chk-step');
    const icon = it.done ? '✅' : (it.active ? '🔵' : '⚪');
    const meta = it.done ? (`@ ${fmtMMSS(it.tsSec)} ×${it.count || 1}`) : (it.active ? 'ACTIVE' : 'PENDING');
    return `<div class="${cls}"><span class="st-num mono">${icon} STEP ${idx + 1}</span><span class="st-lbl">${esc(it.label)}</span><span class="st-meta mono">${esc(meta)}</span></div>`;
  }).join('');
}

function renderBreakdown(bd, envSec){
  const items = [
    ['busted_wasted', '🚨 Busted / Wasted', '#ef4444'],
    ['wall_pin', '🧱 Wall / Pillar Pin (>10s)', '#f97316'],
    ['stationary_stall', '🅿️ Stationary Stall (>10s)', '#f59e0b'],
    ['water', '🌊 Water (>5s)', '#38bdf8'],
    ['unintended_pause', '⏸️ Unintended Pause (>5s)', '#c084fc'],
    ['tri_leak', '⚠️ TriLeak Bailout', '#f43f5e'],
  ];
  const vals = items.map(([k]) => Number((bd || {})[k]) || 0);
  const tot = vals.reduce((a, b) => a + b, 0);
  const maxV = Math.max(30, ...vals);
  document.getElementById('bdTotal').textContent = `${tot.toFixed(1)}s (${(tot / 60).toFixed(2)} min)` + (envSec > 0 ? ` · EnvInt ${envSec.toFixed(0)}s` : '');
  document.getElementById('deadBreakdownBox').innerHTML = items.map(([k, lbl, col], i) => {
    const v = vals[i];
    const pct = Math.min(100, (v / maxV) * 100);
    return `<div class="bd-row"><span>${lbl}</span><div class="bd-track"><div class="bd-fill" style="width:${pct.toFixed(1)}%;background:${col};"></div></div><span class="mono" style="text-align:right;color:${v > 0 ? col : '#64748b'};font-weight:800;">${v.toFixed(1)}s</span></div>`;
  }).join('');
}

function renderEvents(milestones){
  const list = (milestones || []).slice().reverse();
  document.getElementById('evCount').textContent = `${list.length} events`;
  if (!list.length){
    document.getElementById('eventLogBox').innerHTML = '<div class="mono" style="color:#64748b;padding:8px;">Waiting for verified milestones...</div>';
    return;
  }
  document.getElementById('eventLogBox').innerHTML = list.map(m => {
    const inc = !!m.isIncident;
    const isPatch = m.kind === 'hotfix_patch';
    const badge = isPatch ? '🔧' : (inc ? '🚨' : (m.kind === 'car_sold' ? '💰' : (m.kind === 'waypoint_set' ? '📍' : (m.kind === 'survival_escape' ? '🛡️' : '🚗'))));
    const pts = isPatch ? 'HOTFIX' : (inc ? 'PENALTY' : `+${Number(m.deltaB || 0).toFixed(0)} B`);
    const pCol = isPatch ? '#f472b6' : (inc ? '#f87171' : '#4ade80');
    return `<div class="ev-item ${inc ? 'inc' : ''}" style="${isPatch ? 'border-color:#831843;background:#23091a;' : ''}"><span class="mono" style="color:#94a3b8;">${fmtMMSS(m.t)}</span><span>${badge} <b>${esc(m.label)}</b></span><span class="mono" style="color:#64748b;">${esc(m.detail)}</span><span class="mono" style="margin-left:auto;font-weight:900;color:${pCol};">${pts}</span></div>`;
  }).join('');
}

function openClipModal(localUrl, title, driveUrl){
  const bg = document.getElementById('clipModal');
  const vid = document.getElementById('clipModalVideo');
  const ttl = document.getElementById('clipModalTitle');
  const drv = document.getElementById('clipModalDrive');
  ttl.textContent = title || '🎬 Featured Clip';
  if (driveUrl){
    drv.href = driveUrl;
    drv.style.display = 'inline-block';
  } else {
    drv.style.display = 'none';
  }
  vid.src = localUrl;
  bg.classList.add('open');
  vid.play().catch(() => {});
}
function closeClipModal(){
  const bg = document.getElementById('clipModal');
  const vid = document.getElementById('clipModalVideo');
  bg.classList.remove('open');
  try { vid.pause(); vid.removeAttribute('src'); vid.load(); } catch (_) {}
}
window.addEventListener('keydown', ev => {
  const clipOpen = document.getElementById('clipModal').classList.contains('open');
  if (ev.key === 'Escape'){
    if (clipOpen) { closeClipModal(); return; }
    if (elbOpen) { closeEpochLightbox(); return; }
  }
  if (!clipOpen && elbOpen){
    if (ev.key === 'ArrowLeft'){ ev.preventDefault(); stepEpochLightbox(-1); }
    else if (ev.key === 'ArrowRight'){ ev.preventDefault(); stepEpochLightbox(1); }
  }
});

let historyAsc = [];
let elbOpen = false;
let elbEpochId = 0;

function epochBarColor(e){
  const eid = Number(e.epochId || 0);
  const sc = Number(e.finalScore || 0);
  if (eid > 0 && eid <= 5) return '#64748b';
  if (sc >= 12000) return '#22d3ee';
  if (sc >= 7000) return '#22c55e';
  if (sc >= 0) return '#facc15';
  return '#ef4444';
}

function renderTrendStrip(asc){
  const box = document.getElementById('epochTrendStrip');
  if (!box) return;
  if (!asc || !asc.length){
    box.innerHTML = '<div class="mono" style="color:#64748b;padding:12px;">Waiting for completed epochs...</div>';
    return;
  }
  const strictMax = Math.max(5000, ...asc.filter(e => Number(e.epochId || 0) > 5).map(e => Number(e.finalScore || 0)));
  box.innerHTML = asc.map(e => {
    const eid = Number(e.epochId || 0);
    const sc = Number(e.finalScore || 0);
    const hPct = eid <= 5 ? Math.min(72, Math.max(18, (Math.max(0, sc) / 40000) * 72)) : (sc <= 0 ? 12 : Math.min(100, Math.max(14, (sc / strictMax) * 100)));
    const col = epochBarColor(e);
    const ins0 = (e.insights && e.insights[0]) ? ` — ${e.insights[0]}` : '';
    const tip = `E${String(eid).padStart(2,'0')} · S=${sc.toFixed(1)} · T_dead=${Number(e.T_dead_min||0).toFixed(2)}m${ins0}`;
    return `<button type="button" class="tbar-col" title="${esc(tip)}" onclick="openEpochLightbox(${eid})"><span class="tbar-fill" style="height:${hPct.toFixed(0)}%;background:${col};"></span><span class="tbar-lbl mono">${eid}</span></button>`;
  }).join('');
}

function renderElbScrubber(){
  const box = document.getElementById('elbScrub');
  if (!box || !historyAsc.length) return;
  const strictMax = Math.max(5000, ...historyAsc.filter(e => Number(e.epochId || 0) > 5).map(e => Number(e.finalScore || 0)));
  box.innerHTML = historyAsc.map(e => {
    const eid = Number(e.epochId || 0);
    const sc = Number(e.finalScore || 0);
    const hPct = eid <= 5 ? 45 : (sc <= 0 ? 18 : Math.min(100, Math.max(18, (sc / strictMax) * 100)));
    const active = eid === elbEpochId ? ' active' : '';
    return `<button type="button" class="elb-sbar${active}" title="E${String(eid).padStart(2,'0')} (${sc.toFixed(0)})" style="height:${hPct.toFixed(0)}%;background:${epochBarColor(e)};" onclick="openEpochLightbox(${eid})"></button>`;
  }).join('');
}

function renderEpochLightbox(){
  if (!historyAsc.length) return;
  let idx = historyAsc.findIndex(e => Number(e.epochId || 0) === elbEpochId);
  if (idx < 0) idx = historyAsc.length - 1;
  const e = historyAsc[idx];
  elbEpochId = Number(e.epochId || 0);
  const eidStr = `E${String(elbEpochId).padStart(2,'0')}`;
  const win = String(e.startedAt || '').slice(11, 16) + '–' + String(e.endedAt || '').slice(11, 16);
  const isLegacy = elbEpochId > 0 && elbEpochId <= 5;
  document.getElementById('elbTitle').textContent = `${eidStr} · ${win}${isLegacy ? ' (LEGACY)' : ''}`;
  document.getElementById('elbCounter').textContent = `${idx + 1} / ${historyAsc.length}`;

  const sel = document.getElementById('elbSelect');
  if (sel.options.length !== historyAsc.length){
    sel.innerHTML = historyAsc.slice().reverse().map(it => {
      const id = Number(it.epochId || 0);
      return `<option value="${id}">E${String(id).padStart(2,'0')} · S=${Number(it.finalScore||0).toFixed(0)}</option>`;
    }).join('');
  }
  sel.value = String(elbEpochId);

  const sc = Number(e.finalScore || 0);
  const scCol = isLegacy ? '#94a3b8' : (sc >= 0 ? '#4ade80' : '#f87171');
  const td = Number(e.T_dead_min || 0);
  const tdCol = td > 2 ? '#f87171' : (td <= 0.4 ? '#4ade80' : '#facc15');
  const elbKpiList = [
    `<span class="elb-kpi" style="color:${scCol};border-color:${scCol}55;">Final S: ${sc.toFixed(1)}</span>`,
    `<span class="elb-kpi">Peak: ${Number(e.peakScore||0).toFixed(1)}</span>`,
    `<span class="elb-kpi" style="color:#38bdf8;">B: ${Number(e.B||0).toFixed(1)}</span>`,
    `<span class="elb-kpi" style="color:${tdCol};">T_dead: ${td.toFixed(2)}m</span>`,
    `<span class="elb-kpi">A: ${Number(e.A||0).toFixed(2)}x</span>`,
    `<span class="elb-kpi" style="color:#22d3ee;">U_eff: ${Number(e.U_eff_pct||0).toFixed(1)}%</span>`,
  ];
  if (e.Q_drive != null){
    elbKpiList.push(`<span class="elb-kpi" style="color:#4ade80;">Q: ${Number(e.Q_drive).toFixed(2)}x · Δdist ${Number(e.distClosedKm||0).toFixed(2)}km</span>`);
    elbKpiList.push(`<span class="elb-kpi">crash ${Number(e.crashesPerMin||0).toFixed(1)}/m · flip ${Number(e.flipsPerSec||0).toFixed(2)}/s · spd ${Number(e.meanCruiseSpeed||0).toFixed(2)}</span>`);
  }
  elbKpiList.push(`<span class="elb-kpi">偷:${e.steals||0} GPS:${e.gpsLocks||0} 逃:${e.survivals||0}</span>`);
  const aud = e.verifiedSellAudit;
  const sellTxt = (e.sells || 0) > 0
    ? `SELL: ${e.sells} (≥1k:${e.sellsOver1km||0} <1k:${e.sellsShort1km||0})`
    : (aud ? `SELL: 0 (✓實證 ${aud.verifiedSells} · $${Number(aud.payoutUsd||0).toLocaleString()} ${aud.tier||''})` : 'SELL: 0');
  elbKpiList.push(`<span class="elb-kpi" style="color:#facc15;">${esc(sellTxt)}</span>`);
  document.getElementById('elbKpis').innerHTML = elbKpiList.join('');

  const localChart = e.chartFile ? `/api/v3/scoreboard/chart/${encodeURIComponent(e.chartFile)}` : '';
  const img = document.getElementById('elbImg');
  const emp = document.getElementById('elbEmpty');
  const rawL = document.getElementById('elbRawLink');
  const drvL = document.getElementById('elbDriveChart');
  if (localChart){
    img.src = localChart;
    img.style.display = 'block';
    emp.style.display = 'none';
    rawL.href = localChart;
    rawL.style.display = 'inline-block';
  } else {
    img.removeAttribute('src');
    img.style.display = 'none';
    emp.style.display = 'block';
    rawL.style.display = 'none';
  }
  if (e.chartDriveUrl){
    drvL.href = e.chartDriveUrl;
    drvL.style.display = 'inline-block';
  } else {
    drvL.style.display = 'none';
  }

  const insList = (e.insights && e.insights.length) ? e.insights : ['尚無本輪摘要結論'];
  document.getElementById('elbInsights').innerHTML = insList.map((txt, i) =>
    `<div class="elb-ins-card"><span style="color:${i===0?'#38bdf8':(i===1?'#4ade80':'#facc15')};">💡</span><span>${esc(txt)}</span></div>`
  ).join('');

  const clips = e.featuredClips || [];
  const clipsBox = document.getElementById('elbClips');
  if (clips.length){
    clipsBox.innerHTML = '<span class="mono" style="font-size:11px;color:#94a3b8;font-weight:800;">🎬 30FPS 影片:</span>' + renderFeaturedClipsCell(clips);
  } else {
    clipsBox.innerHTML = '<span class="mono" style="font-size:11px;color:#64748b;">🎬 本輪尚無精選影片</span>';
  }

  const atFirst = idx <= 0;
  const atLast = idx >= historyAsc.length - 1;
  document.getElementById('elbPrevFloat').disabled = atFirst;
  document.getElementById('elbPrevBtn').disabled = atFirst;
  document.getElementById('elbNextFloat').disabled = atLast;
  document.getElementById('elbNextBtn').disabled = atLast;
  renderElbScrubber();
}

function openEpochLightbox(epochId){
  if (!historyAsc.length) return;
  elbEpochId = Number(epochId || 0);
  elbOpen = true;
  renderEpochLightbox();
  document.getElementById('epochLightbox').classList.add('open');
}
function openLatestLightbox(){
  if (!historyAsc.length) return;
  openEpochLightbox(Number(historyAsc[historyAsc.length - 1].epochId || 0));
}
function jumpEpochLightbox(epochId){
  if (!epochId) return;
  elbEpochId = epochId;
  renderEpochLightbox();
}
function stepEpochLightbox(delta){
  if (!historyAsc.length) return;
  let idx = historyAsc.findIndex(e => Number(e.epochId || 0) === elbEpochId);
  if (idx < 0) idx = historyAsc.length - 1;
  const nextIdx = Math.max(0, Math.min(historyAsc.length - 1, idx + delta));
  if (nextIdx === idx) return;
  elbEpochId = Number(historyAsc[nextIdx].epochId || 0);
  const img = document.getElementById('elbImg');
  img.style.transform = `translateX(${delta > 0 ? '-18px' : '18px'})`;
  img.style.opacity = '0.5';
  setTimeout(() => {
    renderEpochLightbox();
    img.style.transform = 'translateX(0)';
    img.style.opacity = '1';
  }, 60);
}
function closeEpochLightbox(){
  elbOpen = false;
  document.getElementById('epochLightbox').classList.remove('open');
}

// Touch & Mouse Drag Swipe on Lightbox Chart Stage
(function bindLightboxSwipe(){
  const stage = document.getElementById('elbStage');
  const img = document.getElementById('elbImg');
  if (!stage || !img) return;
  let startX = 0, startY = 0, curDx = 0, dragging = false;
  const begin = (x, y) => { startX = x; startY = y; curDx = 0; dragging = true; stage.classList.add('dragging'); img.style.transition = 'none'; };
  const move = (x, y) => {
    if (!dragging) return;
    const dx = x - startX, dy = y - startY;
    if (Math.abs(dx) > Math.abs(dy) * 0.8){
      curDx = dx;
      img.style.transform = `translateX(${Math.max(-140, Math.min(140, dx * 0.55))}px)`;
    }
  };
  const end = () => {
    if (!dragging) return;
    dragging = false;
    stage.classList.remove('dragging');
    img.style.transition = 'transform .16s ease,opacity .16s ease';
    img.style.transform = 'translateX(0)';
    if (curDx <= -48) stepEpochLightbox(1);
    else if (curDx >= 48) stepEpochLightbox(-1);
    curDx = 0;
  };
  stage.addEventListener('touchstart', ev => { if (ev.touches.length === 1) begin(ev.touches[0].clientX, ev.touches[0].clientY); }, {passive:true});
  stage.addEventListener('touchmove', ev => { if (ev.touches.length === 1) move(ev.touches[0].clientX, ev.touches[0].clientY); }, {passive:true});
  stage.addEventListener('touchend', end);
  stage.addEventListener('touchcancel', end);
  stage.addEventListener('mousedown', ev => { if (ev.target.closest('button')) return; begin(ev.clientX, ev.clientY); });
  window.addEventListener('mousemove', ev => { if (dragging) move(ev.clientX, ev.clientY); });
  window.addEventListener('mouseup', end);
})();

function renderFeaturedClipsCell(clips){
  if (!clips || !clips.length){
    return '<span style="color:#475569;">待整理...</span>';
  }
  return '<div class="clip-cell">' + clips.map(c => {
    const isGold = c.role === 'highlight';
    const cls = isGold ? 'clip-pill gold' : 'clip-pill evid';
    const durTxt = c.durationSec ? ` ${Math.round(c.durationSec)}s` : '';
    const tip = `${c.title || c.namedFile} (${c.bucket})`;
    const label = `${c.badge}${durTxt}`;
    if (c.hasLocal && c.localUrl){
      const playBtn = `<button type="button" class="${cls}" title="即時播放本地 30FPS 影片: ${esc(tip)}" onclick="openClipModal(${esc(JSON.stringify(c.localUrl))}, ${esc(JSON.stringify(c.badge + ' · ' + (c.title || c.namedFile)))}, ${esc(JSON.stringify(c.driveUrl || ''))})">▶ ${esc(label)}</button>`;
      const drv = c.driveUrl ? `<a class="clip-sub" href="${esc(c.driveUrl)}" target="_blank" title="開啟 Google Drive 備份: ${esc(tip)}">Drive↗</a>` : '';
      return playBtn + drv;
    }
    if (c.driveUrl){
      return `<a class="${cls}" href="${esc(c.driveUrl)}" target="_blank" title="開啟 Google Drive 30FPS 影片: ${esc(tip)}">${esc(label)} ↗</a>`;
    }
    return `<span class="${cls}" title="${esc(tip)}">${esc(label)}</span>`;
  }).join('') + '</div>';
}

function renderInsightsCell(insights){
  const list = (insights && insights.length) ? insights.slice(0, 2) : [];
  if (!list.length) return '<span style="color:#475569;">-</span>';
  return '<div class="ins-cell">' + list.map((s, i) => `<span class="ins-pill${i === 0 ? ' first' : ''}">${esc(s)}</span>`).join('') + '</div>';
}

function renderRolling5(r5){
  if (!r5) return;
  const pill = document.getElementById('r5WindowPill');
  if (pill){
    const srcLbl = r5.source === 'rolling5_v2' ? `V2 ${r5.v2Count}/5 ep` : (r5.source === 'live_v2' ? 'Live V2 Preview' : 'V2 Ready (E153+)');
    pill.textContent = `${r5.windowLabel || '--'} · ${srcLbl}`;
  }
  const distEl = document.getElementById('r5Dist');
  if (distEl){
    distEl.textContent = r5.avgDistClosedKm != null ? `${Number(r5.avgDistClosedKm).toFixed(2)} km` : '待 V2 首輪';
    distEl.style.color = r5.avgDistClosedKm != null && r5.avgDistClosedKm >= 0.8 ? '#4ade80' : '#22d3ee';
  }
  const crEl = document.getElementById('r5Crash');
  if (crEl){
    crEl.textContent = r5.avgCrashesPerMin != null ? `${Number(r5.avgCrashesPerMin).toFixed(2)}/m` : '--';
    crEl.style.color = r5.avgCrashesPerMin == null ? '#64748b' : (r5.avgCrashesPerMin <= 0.5 ? '#4ade80' : (r5.avgCrashesPerMin <= 2.0 ? '#facc15' : '#f87171'));
  }
  const flEl = document.getElementById('r5Flips');
  if (flEl){
    flEl.textContent = r5.avgFlipsPerSec != null ? `${Number(r5.avgFlipsPerSec).toFixed(3)}/s` : '--';
    flEl.style.color = r5.avgFlipsPerSec == null ? '#64748b' : (r5.avgFlipsPerSec <= 0.15 ? '#4ade80' : (r5.avgFlipsPerSec <= 0.35 ? '#38bdf8' : '#f87171'));
  }
  const spEl = document.getElementById('r5Speed');
  const spSub = document.getElementById('r5SpeedSub');
  if (spEl){
    spEl.textContent = r5.avgCruiseSpeed != null ? Number(r5.avgCruiseSpeed).toFixed(3) : '--';
    spEl.style.color = r5.avgCruiseSpeed == null ? '#64748b' : (r5.avgCruiseSpeed >= 0.50 ? '#4ade80' : '#c084fc');
    if (spSub) spSub.textContent = r5.avgCruiseSpeed != null ? `≈ ${Math.round(Number(r5.avgCruiseSpeed) * 115)} km/h cruise` : 'corridor / evade egoSpeed';
  }
  const s1kEl = document.getElementById('r5Sells1k');
  const sSub = document.getElementById('r5SellsSub');
  if (s1kEl){
    s1kEl.textContent = String(r5.sellsOver1km || 0);
    s1kEl.style.color = (r5.sellsOver1km || 0) > 0 ? '#4ade80' : '#facc15';
  }
  if (sSub){
    sSub.textContent = `all ≥1km: ${r5.totalSellsOver1km || 0} · 實證總賣: ${r5.totalVerifiedSells || 0}`;
  }
  const qEl = document.getElementById('r5QDrive');
  const ctxEl = document.getElementById('r5CtxSub');
  if (qEl){
    qEl.textContent = r5.avgQDrive != null ? `${Number(r5.avgQDrive).toFixed(2)}x` : '--';
    qEl.style.color = r5.avgQDrive == null ? '#64748b' : (r5.avgQDrive >= 1.05 ? '#4ade80' : (r5.avgQDrive >= 0.90 ? '#facc15' : '#f87171'));
  }
  if (ctxEl){
    const avgS = r5.avgFinalScore != null ? Number(r5.avgFinalScore).toFixed(0) : '--';
    const avgU = r5.avgUeffPct != null ? `${Number(r5.avgUeffPct).toFixed(1)}%` : '--';
    const avgT = r5.avgTDeadMin != null ? `${Number(r5.avgTDeadMin).toFixed(2)}m` : '--';
    ctxEl.textContent = `5-ep S ${avgS} · U ${avgU} · T_d ${avgT}`;
  }
}

function renderHistory(hist, driveRootUrl){
  const asc = (hist || []).slice().sort((a, b) => Number(a.epochId || 0) - Number(b.epochId || 0));
  historyAsc = asc;
  renderTrendStrip(asc);
  const btnGal = document.getElementById('btnOpenGallery');
  if (btnGal && asc.length){
    btnGal.textContent = `🖼️ 滑動檢視全部圖表 (E01–E${String(asc[asc.length - 1].epochId || asc.length).padStart(2,'0')})`;
  }
  const list = asc.slice().reverse();
  const libEl = document.getElementById('driveLibLink');
  if (libEl && driveRootUrl){
    libEl.href = driveRootUrl;
    libEl.style.display = 'inline';
  }
  document.getElementById('histSummary').textContent = `${list.length} completed epochs`;
  if (!list.length){
    document.getElementById('histTbody').innerHTML = '<tr><td colspan="13" style="text-align:center;color:#64748b;padding:16px;">No finalized epochs yet — ready for Epoch 1 launch!</td></tr>';
    return;
  }
  let insertedDivider = false;
  document.getElementById('histTbody').innerHTML = list.map(e => {
    const eid = Number(e.epochId || 0);
    const isLegacy = eid > 0 && eid <= 5;
    let divRow = '';
    if (isLegacy && !insertedDivider && list.some(x => Number(x.epochId || 0) >= 6)){
      insertedDivider = true;
      divRow = `<tr><td colspan="13" style="text-align:center;background:#081729;color:#38bdf8;font-size:10.5px;font-weight:900;letter-spacing:.4px;border-top:1px dashed #22d3ee;border-bottom:1px dashed #22d3ee;padding:5px 8px;">▲ E06+ Strict Physical-Odometer Anti-Cheat Era (Apples-to-Apples) &nbsp;|&nbsp; ▼ E01–E05 Pre-Odometer Legacy Baseline</td></tr>`;
    }
    const sc = Number(e.finalScore || 0);
    const scCol = isLegacy ? '#94a3b8' : (sc >= 0 ? '#4ade80' : '#f87171');
    const chartHref = e.chartFile ? `/api/v3/scoreboard/chart/${encodeURIComponent(e.chartFile)}` : (e.chartDriveUrl || '');
    const chartCell = chartHref
      ? `<button type="button" class="chart-open-btn" onclick="openEpochLightbox(${eid})" title="開啟互動式圖表輪播">🖼️ 檢視</button> <a class="chart-link" href="${esc(chartHref)}" target="_blank" title="新分頁開啟原圖">↗</a>`
      : '-';
    const win = String(e.startedAt || '').slice(11, 16) + '–' + String(e.endedAt || '').slice(11, 16);
    const clipsHtml = renderFeaturedClipsCell(e.featuredClips);
    const insHtml = renderInsightsCell(e.insights);
    const epBadge = isLegacy
      ? `<button type="button" class="ep-open-btn" onclick="openEpochLightbox(${eid})"><b>E${String(eid).padStart(2,'0')}</b> <span style="font-size:9px;padding:1px 4px;border-radius:4px;background:#1e293b;color:#94a3b8;border:1px solid #334155;">LEGACY</span></button>`
      : `<button type="button" class="ep-open-btn" onclick="openEpochLightbox(${eid})"><b>E${String(eid).padStart(2,'0')}</b>${(Number(e.scoreVersion||1)>=2) ? ' <span style="font-size:9px;padding:1px 4px;border-radius:4px;background:#0c2d48;color:#38bdf8;border:1px solid #0284c7;">V2</span>' : ''}</button>`;
    const hasV2 = e.Q_drive != null;
    const v2Cell = hasV2
      ? `<span title="Q_drive=${Number(e.Q_drive).toFixed(2)}x | Δdist=${Number(e.distClosedKm||0).toFixed(2)}km | crash=${Number(e.crashesPerMin||0).toFixed(1)}/m | flip=${Number(e.flipsPerSec||0).toFixed(2)}/s | spd=${Number(e.meanCruiseSpeed||0).toFixed(2)}" style="color:${Number(e.Q_drive)>=1.0?'#4ade80':'#facc15'};">Q${Number(e.Q_drive).toFixed(2)} · ${Number(e.distClosedKm||0).toFixed(2)}k</span>`
      : '<span style="color:#475569;">-</span>';
    const rawSells = Number(e.sells || 0);
    const aud = e.verifiedSellAudit;
    let sellCell = `<span style="color:#facc15;font-weight:900;">${rawSells}</span>`;
    if (rawSells > 0){
      const tags = [];
      if ((e.sellsOver1km || 0) > 0) tags.push(`<span class="sell-badge long">≥1km×${e.sellsOver1km}</span>`);
      if ((e.sellsShort1km || 0) > 0) tags.push(`<span class="sell-badge short">&lt;1km×${e.sellsShort1km}</span>`);
      sellCell = `<span style="color:#facc15;font-weight:900;">${rawSells}</span>${tags.join('')}`;
    } else if (aud){
      const tierStr = aud.tier === '<1km' ? '&lt;1km' : '實證';
      sellCell = `<span style="color:#94a3b8;">0</span><span class="sell-badge audit" title="${esc(aud.noteZh || '')}">✓${aud.verifiedSells} $${Number(aud.payoutUsd||0).toLocaleString()} ${tierStr}</span>`;
    }
    return divRow + `<tr style="${isLegacy ? 'opacity:0.74;' : ''}">
      <td>${epBadge}</td>
      <td>${esc(win)}</td>
      <td style="color:${scCol};font-weight:900;">${sc.toFixed(1)}</td>
      <td>${Number(e.peakScore || 0).toFixed(1)}</td>
      <td style="color:${isLegacy ? '#94a3b8' : '#38bdf8'};">${Number(e.B || 0).toFixed(1)}</td>
      <td style="color:${Number(e.T_dead_min || 0) > 2 ? '#f87171' : '#facc15'};">${Number(e.T_dead_min || 0).toFixed(2)}m</td>
      <td>${Number(e.A || 0).toFixed(2)}x</td>
      <td>${Number(e.U_eff_pct || 0).toFixed(1)}%</td>
      <td>${v2Cell}</td>
      <td>${sellCell}</td>
      <td style="text-align:left;">${insHtml}</td>
      <td style="text-align:left;">${clipsHtml}</td>
      <td>${chartCell}</td>
    </tr>`;
  }).join('');
}

function toggleSbBev3d(){
  const body = document.getElementById('sbBev3dBody');
  const btn = document.getElementById('sbBev3dToggleBtn');
  const frame = document.getElementById('sbBev3dFrame');
  if (!body || !btn) return;
  const hide = body.style.display !== 'none';
  body.style.display = hide ? 'none' : 'block';
  btn.textContent = hide ? '▸ 展開 BEV 3D' : '▾ 收合面板';
  if (frame && frame.contentWindow) {
    frame.contentWindow.postMessage({ type: 'bev3d_vis', active: !hide }, window.location.origin);
  }
}

async function pollScoreboard(){
  try {
    const r = await fetch('/api/v3/scoreboard', {cache:'no-store'});
    if (!r.ok) return;
    const d = await r.json();
    document.getElementById('pSrvTime').textContent = d.serverTime || '--:--:--';

    // Upstream pill
    const up = d.upstream || {};
    const upEl = document.getElementById('pUpstream');
    if (up.connected){
      upEl.textContent = `🟢 PS5 在線 · ${up.aiRunning ? 'AI RUN' : 'AI IDLE'} · ${up.s1State} · SF100=${up.fullSFTakeover ? 'ON' : 'OFF'}`;
      upEl.style.color = '#86efac';
    } else if (up.online){
      upEl.textContent = '🟡 :8766 在線 (PS5 未連線)';
      upEl.style.color = '#fde047';
    } else {
      upEl.textContent = '⚪ :8766 待連線';
      upEl.style.color = '#94a3b8';
    }

    // 30-Min Clock (25m RUN / 5m PIT, dynamic from server clock payload)
    const clk = d.clock || {};
    const runDur = Number(clk.runDurationSec || 1500);
    const cycTot = Number(clk.cycleTotalSec || 1800);
    const pitDur = Math.max(60, cycTot - runDur);
    const isRun = clk.phase === 'RUN';
    const badge = document.getElementById('clkBadge');
    badge.className = 'clock-badge ' + (isRun ? 'run' : 'pit');
    badge.textContent = (isRun ? '🟢 ' : '🟡 ') + (clk.phaseLabel || 'RUN 00–25m');
    document.getElementById('clkSlot').textContent = clk.sprintSlot ? `Sprint Slot ${clk.sprintSlot} / ${clk.sprintTotal || 48}` : 'Pre-Launch Standby (19:00 Start)';
    document.getElementById('clkCountdown').textContent = fmtMMSS(clk.remainingSec);
    document.getElementById('clkCountdown').style.color = isRun ? '#22d3ee' : '#facc15';
    document.getElementById('clkRemLbl').textContent = isRun ? 'RUN TIME REMAINING' : 'PIT STOP REMAINING';
    const pct = isRun ? ((Number(clk.secInCycle || 0) / runDur) * 100) : (((Number(clk.secInCycle || 0) - runDur) / pitDur) * 100);
    const fill = document.getElementById('clkBarFill');
    fill.style.width = Math.max(0, Math.min(100, pct)).toFixed(1) + '%';
    fill.style.background = isRun ? '#22c55e' : '#f59e0b';

    const live = d.live || null;
    const epEl = document.getElementById('pEpochState');
    if (live){
      epEl.textContent = `EPOCH #${String(live.epochId || 1).padStart(2,'0')} · ${live.phase || 'RUNNING'} (${fmtMMSS(live.elapsedSec)}/${fmtMMSS(live.durationSec)})`;
      const cur = live.current || {};
      const mc = live.milestoneCounts || {};
      const S = Number(cur.S || 0), dS = Number(cur.dS || 0);
      document.getElementById('kS').textContent = S.toFixed(1);
      document.getElementById('kS').style.color = S >= 0 ? '#22c55e' : '#ef4444';
      document.getElementById('kPeak').textContent = `Peak ${Number(cur.peakS || 0).toFixed(1)}`;
      document.getElementById('kDS').textContent = `${dS >= 0 ? '+' : ''}${dS.toFixed(2)}/s`;
      document.getElementById('kDS').style.color = dS >= 0 ? '#4ade80' : '#f87171';
      document.getElementById('kDSRaw').textContent = `raw ${Number(cur.dS_raw || 0) >= 0 ? '+' : ''}${Number(cur.dS_raw || 0).toFixed(2)}/s`;
      document.getElementById('kB').textContent = Number(cur.B || 0).toFixed(1);
      document.getElementById('kBSub').textContent = cur.distClosedKm != null ? `Δdist ${Number(cur.distClosedKm).toFixed(2)}km` : 'Monotonic uncapped';
      document.getElementById('kA').textContent = `${Number(cur.A ?? 5).toFixed(2)}x`;
      document.getElementById('kTdead').textContent = `T_dead ${Number(cur.T_dead_min || 0).toFixed(2)}m`;
      const qv = Number(cur.Q_drive ?? 1.0);
      const qEl = document.getElementById('kQDrive');
      if (qEl){
        qEl.textContent = `${qv.toFixed(2)}x`;
        qEl.style.color = qv >= 1.05 ? '#4ade80' : (qv >= 0.90 ? '#38bdf8' : '#f87171');
      }
      const qSub = document.getElementById('kQSub');
      if (qSub){
        qSub.textContent = cur.crashesPerMin != null ? `crash ${Number(cur.crashesPerMin).toFixed(1)}/m • flip ${Number(cur.flipsPerSec||0).toFixed(2)}/s` : 'V1 neutral 1.00x';
      }
      document.getElementById('kCombo').textContent = `${Number(cur.M_combo || 1).toFixed(2)}x`;
      document.getElementById('kStreak').textContent = `streak ${cur.cleanStreak || 0}`;
      document.getElementById('kUeff').textContent = `${Number(cur.U_eff_pct || 0).toFixed(1)}%`;
      document.getElementById('kDrv').textContent = `drv ${Number(cur.drivingSec || 0).toFixed(0)}s • gps ${Number(cur.gpsDrivingSec || 0).toFixed(0)}s`;
      document.getElementById('kSells').textContent = String(mc.car_sold || 0);
      document.getElementById('kMileSub').textContent = cur.sellsOver1km != null
        ? `≥1km: ${cur.sellsOver1km||0} • <1km: ${cur.sellsShort1km||0} • Steal ${mc.car_stolen||0}`
        : `Steal ${mc.car_stolen || 0} • GPS ${mc.waypoint_set || 0} • Surv ${mc.survival_escape || 0}`;
      document.getElementById('pTopFail').textContent = `Top Failure: ${cur.topFailureCause || 'none'}`;
      document.getElementById('sCurveMeta').textContent = `${(live.series || []).length} pts · updated ${live.updatedAt || '-'}`;
      document.getElementById('dsCurveMeta').textContent = `now ${dS >= 0 ? '+' : ''}${dS.toFixed(2)}/s`;
      renderChecklist(live.checklist);
      renderScoreSvg(live.series || [], live.milestones || [], live.durationSec || 1500);
      renderDerivSvg(live.series || [], live.durationSec || 1500, live.milestones || []);
      renderBreakdown(live.deadBreakdownSec, Number(cur.envInterruptSec || 0));
      renderEvents(live.milestones || []);
    } else {
      epEl.textContent = 'STANDBY (READY FOR NEXT EPOCH)';
      renderChecklist(DEFAULT_CHECKLIST);
      renderScoreSvg([], [], 1500);
      renderDerivSvg([], 1500);
      renderBreakdown({}, 0);
      renderEvents([]);
    }
    renderRolling5(d.rolling5 || null);
    renderHistory(d.history || [], d.driveRootUrl || '');
  } catch (_) {}
}

pollScoreboard();
setInterval(pollScoreboard, 1000);
</script>
</body>
</html>
"""


def _sharp3d_list_files() -> List[Dict[str, Any]]:
    SHARP3D_DIR.mkdir(parents=True, exist_ok=True)
    root = SHARP3D_DIR.resolve()
    items: List[Dict[str, Any]] = []
    try:
        for p in sorted(root.iterdir(), key=lambda x: x.name):
            if not p.is_file():
                continue
            if not SHARP3D_NAME_RE.fullmatch(p.name):
                continue
            ext = p.suffix.lower()
            if ext not in SHARP3D_ALLOWED_EXTS:
                continue
            try:
                rp = p.resolve()
                rp.relative_to(root)
                st = rp.stat()
            except (ValueError, OSError):
                continue
            items.append({
                "name": p.name,
                "ext": ext,
                "sizeBytes": int(st.st_size),
                "sizeMB": round(st.st_size / (1024 * 1024), 2),
                "mtime": int(st.st_mtime),
                "url": f"/sharp3d/files/{p.name}",
            })
    except OSError:
        pass
    return items


def _render_sharp3d_waiting_html() -> str:
    files = _sharp3d_list_files()
    by_name = {f["name"]: f for f in files}
    expected = [
        ("slot6_sharp_3d_viewer.html", "互動式 WebGL 3D 場景檢視器"),
        ("slot6_lot_3cars.ply", "Slot 6 停車場三車全解析度 3DGS 模型"),
        ("slot6_lot_redsuv_stalls.ply", "Slot 6 紅車＋停車格全解析度 3DGS 模型"),
    ]
    rows_html = []
    for fname, desc in expected:
        info = by_name.get(fname)
        if info:
            badge = f'<span class="pill ok">✅ 已就緒 ({info["sizeMB"]} MB)</span>'
            link = f'<a class="dl" href="/sharp3d/files/{fname}">下載 / 開啟</a>'
        else:
            badge = '<span class="pill wait">⏳ L4 產生中...</span>'
            link = '<span class="muted">等待上傳</span>'
        rows_html.append(
            f'<div class="row"><div><div class="fn">{fname}</div><div class="desc">{desc}</div></div>'
            f'<div class="right">{badge}{link}</div></div>'
        )
    extra_plys = [f for f in files if f["ext"] == ".ply" and f["name"] not in {e[0] for e in expected}]
    for info in extra_plys:
        rows_html.append(
            f'<div class="row"><div><div class="fn">{info["name"]}</div><div class="desc">額外 3DGS 模型</div></div>'
            f'<div class="right"><span class="pill ok">✅ {info["sizeMB"]} MB</span>'
            f'<a class="dl" href="/sharp3d/files/{info["name"]}">下載</a></div></div>'
        )
    rows_str = "\n".join(rows_html)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="15">
<title>Apple SHARP 3D 場景模型 — PS5 AI Studio</title>
<style>
  :root {{ --bg:#0b1020; --card:#11182c; --bdr:#243252; --txt:#e2e8f0; --dim:#94a3b8; --acc:#34d399; --sky:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","PingFang TC",sans-serif;
          background:radial-gradient(circle at 20% 0%,#13203d,#090d1a 70%); color:var(--txt); min-height:100vh;
          display:flex; align-items:center; justify-content:center; padding:20px; }}
  .card {{ width:100%; max-width:740px; background:var(--card); border:1px solid var(--bdr); border-radius:16px;
           padding:24px; box-shadow:0 20px 60px rgba(0,0,0,.45); }}
  .top {{ display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; margin-bottom:14px; }}
  h1 {{ margin:0; font-size:20px; letter-spacing:.2px; }}
  .spin {{ display:inline-block; width:10px; height:10px; border-radius:50%; background:var(--acc);
           box-shadow:0 0 12px var(--acc); margin-right:8px; animation:pulse 1.5s infinite; }}
  @keyframes pulse {{ 0%,100%{{opacity:1;transform:scale(1)}} 50%{{opacity:.4;transform:scale(.82)}} }}
  .lead {{ color:var(--dim); font-size:14px; line-height:1.6; margin:0 0 18px; }}
  .rows {{ display:flex; flex-direction:column; gap:10px; margin-bottom:20px; }}
  .row {{ display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap;
          background:#0d1426; border:1px solid #1e2a45; border-radius:12px; padding:12px 14px; }}
  .fn {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:13px; font-weight:700; color:#f8fafc; }}
  .desc {{ font-size:12px; color:var(--dim); margin-top:2px; }}
  .right {{ display:flex; align-items:center; gap:10px; }}
  .pill {{ font-size:12px; font-weight:700; padding:4px 10px; border-radius:999px; }}
  .pill.ok {{ background:#064e3b; color:#6ee7b7; border:1px solid #10b981; }}
  .pill.wait {{ background:#1e293b; color:#fde68a; border:1px solid #ca8a04; }}
  .dl {{ color:var(--sky); text-decoration:none; font-size:12px; font-weight:700; }}
  .muted {{ color:#64748b; font-size:12px; }}
  .btns {{ display:flex; gap:10px; flex-wrap:wrap; }}
  .btn {{ text-decoration:none; padding:10px 14px; border-radius:10px; font-size:13px; font-weight:800;
          display:inline-flex; align-items:center; gap:6px; }}
  .btn.pri {{ background:linear-gradient(135deg,#059669,#0d9488); color:#ecfdf5; border:1px solid #34d399; }}
  .btn.sec {{ background:#13203b; color:#bae6fd; border:1px solid #38bdf8; }}
  .btn.ghost {{ background:#161e33; color:#cbd5e1; border:1px solid #334155; }}
  .foot {{ margin-top:16px; font-size:12px; color:#64748b; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; }}
</style>
</head>
<body>
<div class="card">
  <div class="top">
    <h1><span class="spin"></span>Apple SHARP 3D 模型生成中（Slot 6 停車場）</h1>
    <span class="pill wait" id="cd">15 秒後自動重新整理</span>
  </div>
  <p class="lead">
    GCP 雲端 <b>1× L4 GPU</b> 目前正在執行 Apple SHARP + Mask2Former 蒸餾與 3D 模型匯出，
    將自動產出 2 組全解析度 3D Gaussian Splatting（<code>.ply</code>）與互動式 WebGL 檢視器（<code>slot6_sharp_3d_viewer.html</code>）。
    一旦檔案同步回本機，本頁將自動切換為可 360° 旋轉縮放的互動式 3D 場景！
  </p>
  <div class="rows">{rows_str}</div>
  <div class="btns">
    <a class="btn pri" href="/sharp3d/gs">✨ 開啟全解析度 3DGS (.ply) WebGL2 檢視器 ↗</a>
    <a class="btn sec" href="/bev3d">🧊 即時 BEV 3D Voxel ↗</a>
    <a class="btn sec" href="/scoreboard">🏆 30分 Epoch 計分板 ↗</a>
    <a class="btn ghost" href="/">🎮 PS5 AI Studio 主控台</a>
  </div>
  <div class="foot">
    <span>最後檢查：{now_str}</span>
    <span>區網唯讀路由：<code>/sharp3d</code> • <code>/sharp3d/gs</code></span>
  </div>
</div>
<script>
let sec = 15;
setInterval(() => {{
  sec = Math.max(0, sec - 1);
  const el = document.getElementById('cd');
  if (el) el.textContent = sec + ' 秒後自動重新整理';
}}, 1000);
</script>
</body>
</html>"""


SHARP3D_GS_HTML = r"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>Apple SHARP 3DGS (.ply) WebGL2 檢視器 — PS5 AI Studio</title>
<style>
  :root { --bg:#080c16; --panel:rgba(13,19,34,.88); --bdr:#263554; --txt:#e2e8f0; --dim:#94a3b8; --acc:#34d399; --sky:#38bdf8; }
  * { box-sizing:border-box; -webkit-tap-highlight-color:transparent; }
  html,body { margin:0; padding:0; width:100%; height:100%; overflow:hidden; background:var(--bg); color:var(--txt);
              font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","PingFang TC",sans-serif; touch-action:none; }
  #glCanvas { position:fixed; inset:0; width:100%; height:100%; display:block; cursor:grab; }
  #glCanvas:active { cursor:grabbing; }
  .hud-top { position:fixed; top:10px; left:10px; right:10px; z-index:10; display:flex; align-items:center;
             justify-content:space-between; gap:8px; flex-wrap:wrap; pointer-events:none; }
  .bar { pointer-events:auto; display:flex; align-items:center; gap:6px; flex-wrap:wrap;
         background:var(--panel); backdrop-filter:blur(10px); -webkit-backdrop-filter:blur(10px);
         border:1px solid var(--bdr); border-radius:12px; padding:6px 10px; }
  .title { font-size:13px; font-weight:800; color:#f8fafc; white-space:nowrap; }
  .btn, select { background:#131d35; color:#e2e8f0; border:1px solid #304469; border-radius:8px;
                 padding:5px 9px; font-size:12px; font-weight:700; cursor:pointer; text-decoration:none; }
  .btn:hover { border-color:var(--sky); }
  .btn.active { background:#065f46; border-color:var(--acc); color:#ecfdf5; }
  .btn.link { background:#10223d; border-color:#38bdf8; color:#bae6fd; }
  .hud-bot { position:fixed; bottom:10px; left:10px; right:10px; z-index:10; display:flex; align-items:flex-end;
             justify-content:space-between; gap:8px; flex-wrap:wrap; pointer-events:none; }
  .ctrl { pointer-events:auto; display:flex; align-items:center; gap:8px; flex-wrap:wrap;
          background:var(--panel); backdrop-filter:blur(10px); -webkit-backdrop-filter:blur(10px);
          border:1px solid var(--bdr); border-radius:12px; padding:7px 11px; font-size:12px; }
  .ctrl label { display:inline-flex; align-items:center; gap:5px; color:var(--dim); font-weight:600; }
  .ctrl input[type=range] { width:78px; accent-color:var(--acc); }
  .mono { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11px; color:#cbd5e1; }
  .banner { position:fixed; inset:0; z-index:20; display:flex; align-items:center; justify-content:center;
            padding:20px; background:rgba(8,12,22,.82); backdrop-filter:blur(6px); }
  .banner.hide { display:none; }
  .modal { width:100%; max-width:520px; background:#11182c; border:1px solid #2b3e63; border-radius:16px;
           padding:22px; text-align:center; box-shadow:0 20px 60px rgba(0,0,0,.55); }
  .modal h2 { margin:0 0 10px; font-size:18px; }
  .modal p { margin:0 0 14px; font-size:13px; color:var(--dim); line-height:1.6; }
  .prog-wrap { width:100%; height:8px; background:#1e293b; border-radius:999px; overflow:hidden; margin:12px 0; }
  .prog { width:0%; height:100%; background:linear-gradient(90deg,#10b981,#38bdf8); transition:width .18s; }
  .help { color:#94a3b8; font-size:11px; }
</style>
</head>
<body>
<canvas id="glCanvas"></canvas>

<div class="hud-top">
  <div class="bar">
    <span class="title">✨ SHARP 3DGS (.ply)</span>
    <button class="btn active" id="btnScene0" onclick="selectScene('slot6_lot_3cars.ply')">🅿️ 三車停車場</button>
    <button class="btn" id="btnScene1" onclick="selectScene('slot6_lot_redsuv_stalls.ply')">🚙 紅車＋停車格</button>
    <select id="selExtra" style="display:none;" onchange="if(this.value) selectScene(this.value)"></select>
    <a class="btn link" id="btnDl" href="#" style="display:none;" download>⬇ PLY</a>
  </div>
  <div class="bar">
    <a class="btn link" href="/bev3d">🧊 BEV 3D</a>
    <a class="btn link" href="/sharp3d">🌐 輕量版 /sharp3d</a>
    <a class="btn link" href="/scoreboard">🏆 計分板</a>
    <a class="btn" href="/">🎮 主控台</a>
  </div>
</div>

<div class="hud-bot">
  <div class="ctrl">
    <button class="btn" onclick="setPreset('orig')">🎥 原視角</button>
    <button class="btn" onclick="setPreset('iso')">🧊 斜視</button>
    <button class="btn" onclick="setPreset('top')">🦅 俯視</button>
    <button class="btn" onclick="setPreset('side')">🧭 側面</button>
    <label>尺寸 <input id="rngScale" type="range" min="0.4" max="2.0" step="0.05" value="1.0"><span id="lblScale">1.0×</span></label>
    <label>品質
      <select id="selCap" onchange="reloadCurrent()">
        <option value="180000">流暢 180k</option>
        <option value="400000" selected>高清 400k</option>
        <option value="850000">極致 850k</option>
      </select>
    </label>
    <button class="btn" id="btnGamma" onclick="toggleGamma()">色彩: 自動</button>
  </div>
  <div class="ctrl">
    <span class="mono" id="hudStats">初始化 WebGL2...</span>
    <span class="help">左鍵/單指旋轉 • 滾輪/雙指縮放 • 右鍵/雙指平移</span>
  </div>
</div>

<div class="banner" id="overlay">
  <div class="modal">
    <h2 id="ovTitle">載入 Apple SHARP 3DGS 模型中...</h2>
    <p id="ovDesc">正在檢查區網伺服器上的 <code>.ply</code> 檔案。</p>
    <div class="prog-wrap"><div class="prog" id="ovProg"></div></div>
    <div style="display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin-top:12px;">
      <button class="btn active" onclick="pollAndLoad(true)">🔄 立即重試</button>
      <a class="btn link" href="/sharp3d">查看 L4 產生狀態</a>
      <a class="btn" href="/scoreboard">前往計分板</a>
    </div>
  </div>
</div>

<script>
(() => {
  const canvas = document.getElementById('glCanvas');
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, depth: false, preserveDrawingBuffer: false });
  const hudStats = document.getElementById('hudStats');
  const overlay = document.getElementById('overlay');
  const ovTitle = document.getElementById('ovTitle');
  const ovDesc = document.getElementById('ovDesc');
  const ovProg = document.getElementById('ovProg');
  const rngScale = document.getElementById('rngScale');
  const lblScale = document.getElementById('lblScale');
  const selCap = document.getElementById('selCap');
  const selExtra = document.getElementById('selExtra');
  const btnDl = document.getElementById('btnDl');
  const btnGamma = document.getElementById('btnGamma');

  if (window.matchMedia && window.matchMedia('(pointer: coarse)').matches) {
    selCap.value = '180000';
  }

  if (!gl) {
    ovTitle.textContent = '瀏覽器不支援 WebGL2';
    ovDesc.textContent = '請使用最新 Safari / Chrome / Edge 開啟，或改用輕量版 /sharp3d 檢視器。';
    return;
  }

  const VS = `#version 300 es
  precision highp float;
  precision highp int;
  layout(location=0) in vec2 a_quad;
  layout(location=1) in uint a_idx;
  uniform sampler2D u_texPosA;
  uniform sampler2D u_texCol;
  uniform sampler2D u_texCovA;
  uniform sampler2D u_texCovB;
  uniform mat4 u_view;
  uniform mat4 u_proj;
  uniform vec2 u_focal;
  uniform vec2 u_viewport;
  uniform float u_splatScale;
  uniform float u_gammaPow;
  out vec2 v_local;
  out vec4 v_color;

  void main() {
    ivec2 tc = ivec2(int(a_idx & 2047u), int(a_idx >> 11u));
    vec4 posA = texelFetch(u_texPosA, tc, 0);
    vec4 t = u_view * vec4(posA.xyz, 1.0);
    float z = -t.z;
    if (z <= 0.12 || z > 220.0 || posA.a < 0.015) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      v_local = vec2(0.0);
      v_color = vec4(0.0);
      return;
    }
    vec4 clip = u_proj * t;
    vec3 ndc = clip.xyz / clip.w;
    if (abs(ndc.x) > 1.35 || abs(ndc.y) > 1.35) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      v_local = vec2(0.0);
      v_color = vec4(0.0);
      return;
    }
    vec4 covA = texelFetch(u_texCovA, tc, 0);
    vec4 covB = texelFetch(u_texCovB, tc, 0);
    mat3 Vrk = mat3(
      covA.x, covA.y, covA.z,
      covA.y, covA.w, covB.x,
      covA.z, covB.x, covB.y
    );
    mat3 R = mat3(u_view);
    mat3 covV = R * Vrk * transpose(R);
    float limX = 1.3 * (0.5 * u_viewport.x / u_focal.x);
    float limY = 1.3 * (0.5 * u_viewport.y / u_focal.y);
    float tx = clamp(t.x / z, -limX, limX) * z;
    float ty = clamp(t.y / z, -limY, limY) * z;
    float invZ = 1.0 / z;
    float invZ2 = invZ * invZ;
    vec3 row0 = vec3(u_focal.x * invZ, 0.0, u_focal.x * tx * invZ2);
    vec3 row1 = vec3(0.0, u_focal.y * invZ, u_focal.y * ty * invZ2);
    vec3 c0 = covV * row0;
    vec3 c1 = covV * row1;
    float sc2 = u_splatScale * u_splatScale;
    float a = dot(row0, c0) * sc2 + 0.30;
    float b = dot(row0, c1) * sc2;
    float c = dot(row1, c1) * sc2 + 0.30;

    float mid = 0.5 * (a + c);
    float det = a * c - b * b;
    float disc = sqrt(max(0.05, mid * mid - det));
    float lam1 = max(0.10, mid + disc);
    float lam2 = max(0.10, mid - disc);
    vec2 eig1 = vec2(b, lam1 - a);
    float elen = length(eig1);
    eig1 = (elen > 1e-6) ? (eig1 / elen) : vec2(1.0, 0.0);
    vec2 eig2 = vec2(-eig1.y, eig1.x);

    float maxR = min(u_viewport.x, u_viewport.y) * 0.18;
    float r1 = min(sqrt(lam1) * 3.0, maxR);
    float r2 = min(sqrt(lam2) * 3.0, maxR);
    vec2 pxOff = a_quad.x * r1 * eig1 + a_quad.y * r2 * eig2;
    vec2 ndcOff = pxOff * (2.0 / u_viewport);

    gl_Position = vec4(ndc.xy + ndcOff, ndc.z, 1.0);
    v_local = a_quad * 3.0;
    vec3 rgb = texelFetch(u_texCol, tc, 0).rgb;
    if (abs(u_gammaPow - 1.0) > 0.01) {
      rgb = pow(clamp(rgb, 0.0, 1.0), vec3(u_gammaPow));
    }
    v_color = vec4(rgb, posA.a);
  }`;

  const FS = `#version 300 es
  precision highp float;
  in vec2 v_local;
  in vec4 v_color;
  out vec4 fragColor;
  void main() {
    float r2 = dot(v_local, v_local);
    if (r2 > 9.0) discard;
    float alpha = v_color.a * exp(-0.5 * r2);
    if (alpha < 0.012) discard;
    fragColor = vec4(v_color.rgb * alpha, alpha);
  }`;

  function compile(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(s) || 'shader compile error');
    }
    return s;
  }
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(prog) || 'program link error');
  }
  gl.useProgram(prog);

  const uLoc = {
    texPosA: gl.getUniformLocation(prog, 'u_texPosA'),
    texCol: gl.getUniformLocation(prog, 'u_texCol'),
    texCovA: gl.getUniformLocation(prog, 'u_texCovA'),
    texCovB: gl.getUniformLocation(prog, 'u_texCovB'),
    view: gl.getUniformLocation(prog, 'u_view'),
    proj: gl.getUniformLocation(prog, 'u_proj'),
    focal: gl.getUniformLocation(prog, 'u_focal'),
    viewport: gl.getUniformLocation(prog, 'u_viewport'),
    splatScale: gl.getUniformLocation(prog, 'u_splatScale'),
    gammaPow: gl.getUniformLocation(prog, 'u_gammaPow'),
  };

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const quadBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  const idxBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, idxBuf);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0);
  gl.vertexAttribDivisor(1, 1);

  function makeDataTex(unit) {
    const tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }
  const texPosA = makeDataTex(0);
  const texCol = makeDataTex(1);
  const texCovA = makeDataTex(2);
  const texCovB = makeDataTex(3);
  gl.uniform1i(uLoc.texPosA, 0);
  gl.uniform1i(uLoc.texCol, 1);
  gl.uniform1i(uLoc.texCovA, 2);
  gl.uniform1i(uLoc.texCovB, 3);

  // Scene & camera state (right-handed +Y up; camera orbits around target)
  let splatCount = 0;
  let posXYZ = null; // Float32Array (N * 3) for fast depth sort
  let sortedIdx = null;
  let depthKeys = null;
  const counts = new Uint32Array(65536);
  let lastSortDir = [99, 99, 99];
  let currentFile = 'slot6_lot_3cars.ply';
  let gammaMode = 0; // 0=auto (1.0), 1=sRGB lift (1/2.2), 2=linear darken (1.25)
  let splatScale = 1.0;
  let sceneCenter = [0, 0, -6.5];
  let sceneRadius = 6.5;

  const cam = { yaw: 0.0, pitch: 0.14, dist: 6.5, tx: 0.0, ty: 0.0, tz: -6.5, fovDeg: 52.0 };

  rngScale.addEventListener('input', () => {
    splatScale = parseFloat(rngScale.value) || 1.0;
    lblScale.textContent = splatScale.toFixed(2) + '×';
  });

  window.toggleGamma = () => {
    gammaMode = (gammaMode + 1) % 3;
    btnGamma.textContent = gammaMode === 0 ? '色彩: 自動' : (gammaMode === 1 ? '色彩: sRGB提亮' : '色彩: 高對比');
  };

  window.setPreset = (mode) => {
    const [cx, cy, cz] = sceneCenter;
    const r = Math.max(2.5, sceneRadius);
    cam.tx = cx; cam.ty = cy; cam.tz = cz;
    if (mode === 'orig') { cam.yaw = 0.0; cam.pitch = 0.06; cam.dist = Math.max(2.0, Math.abs(cz)); }
    else if (mode === 'iso') { cam.yaw = 0.55; cam.pitch = 0.42; cam.dist = r * 1.15; }
    else if (mode === 'top') { cam.yaw = 0.0; cam.pitch = 1.38; cam.dist = r * 1.45; }
    else if (mode === 'side') { cam.yaw = -1.25; cam.pitch = 0.22; cam.dist = r * 1.15; }
    lastSortDir = [99, 99, 99];
  };

  function buildViewProj(w, h) {
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const ex = cam.tx + cam.dist * cp * sy;
    const ey = cam.ty + cam.dist * sp;
    const ez = cam.tz + cam.dist * cp * cy;
    let fx = cam.tx - ex, fy = cam.ty - ey, fz = cam.tz - ez;
    const fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl; fy /= fl; fz /= fl;
    let sx = -fz, sy2 = 0, sz = fx; // cross(f, up=(0,1,0))
    const sl = Math.hypot(sx, sy2, sz) || 1;
    sx /= sl; sz /= sl;
    const ux = sy2 * fz - sz * fy, uy = sz * fx - sx * fz, uz = sx * fy - sy2 * fx;
    const view = new Float32Array([
      sx, ux, -fx, 0,
      sy2, uy, -fy, 0,
      sz, uz, -fz, 0,
      -(sx * ex + sy2 * ey + sz * ez),
      -(ux * ex + uy * ey + uz * ez),
      (fx * ex + fy * ey + fz * ez),
      1,
    ]);
    const fovRad = cam.fovDeg * Math.PI / 180;
    const f = 1.0 / Math.tan(0.5 * fovRad);
    const aspect = w / Math.max(1, h);
    const near = 0.1, far = 250.0;
    const nf = 1.0 / (near - far);
    const proj = new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, (2 * far * near) * nf, 0,
    ]);
    const fyPx = 0.5 * h * f;
    const fxPx = fyPx;
    return { view, proj, fxPx, fyPx, fwd: [fx, fy, fz], right: [sx, sy2, sz], up: [ux, uy, uz] };
  }

  function sortSplats(view) {
    if (!splatCount || !posXYZ) return;
    const m2 = view[2], m6 = view[6], m10 = view[10]; // camera -Z axis components
    const dot = m2 * lastSortDir[0] + m6 * lastSortDir[1] + m10 * lastSortDir[2];
    if (dot > 0.99996) return;
    lastSortDir = [m2, m6, m10];

    let zMin = Infinity, zMax = -Infinity;
    for (let i = 0, p = 0; i < splatCount; i++, p += 3) {
      const z = m2 * posXYZ[p] + m6 * posXYZ[p + 1] + m10 * posXYZ[p + 2];
      if (z < zMin) zMin = z;
      if (z > zMax) zMax = z;
    }
    const span = Math.max(1e-4, zMax - zMin);
    const invSpan = 65535.0 / span;
    counts.fill(0);
    for (let i = 0, p = 0; i < splatCount; i++, p += 3) {
      const z = m2 * posXYZ[p] + m6 * posXYZ[p + 1] + m10 * posXYZ[p + 2];
      // Smaller z in GL view space = FARTHER away (more negative); paint back-to-front -> ascending z!
      const b = Math.min(65535, Math.max(0, ((z - zMin) * invSpan) | 0));
      depthKeys[i] = b;
      counts[b]++;
    }
    let acc = 0;
    for (let b = 0; b < 65536; b++) {
      const c = counts[b];
      counts[b] = acc;
      acc += c;
    }
    for (let i = 0; i < splatCount; i++) {
      sortedIdx[counts[depthKeys[i]]++] = i;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, idxBuf);
    gl.bufferData(gl.ARRAY_BUFFER, sortedIdx, gl.DYNAMIC_DRAW);
  }

  const PLY_SIZES = { char:1, int8:1, uchar:1, uint8:1, short:2, int16:2, ushort:2, uint16:2, int:4, int32:4, uint:4, uint32:4, float:4, float32:4, double:8, float64:8 };

  function readProp(dv, off, typ) {
    switch (typ) {
      case 'float': case 'float32': return dv.getFloat32(off, true);
      case 'double': case 'float64': return dv.getFloat64(off, true);
      case 'uchar': case 'uint8': return dv.getUint8(off);
      case 'char': case 'int8': return dv.getInt8(off);
      case 'short': case 'int16': return dv.getInt16(off, true);
      case 'ushort': case 'uint16': return dv.getUint16(off, true);
      case 'int': case 'int32': return dv.getInt32(off, true);
      case 'uint': case 'uint32': return dv.getUint32(off, true);
      default: return 0;
    }
  }

  function parse3DGSPLY(buf, maxSplats) {
    const u8 = new Uint8Array(buf);
    const maxHdr = Math.min(u8.length, 65536);
    const hdrText = new TextDecoder('ascii').decode(u8.subarray(0, maxHdr));
    const endIdx = hdrText.indexOf('end_header');
    if (endIdx < 0) throw new Error('無效的 PLY 檔頭（找不到 end_header）');
    let bodyOff = endIdx + 'end_header'.length;
    if (u8[bodyOff] === 13) bodyOff++;
    if (u8[bodyOff] === 10) bodyOff++;

    const lines = hdrText.slice(0, endIdx).split(/\r?\n/);
    const elements = [];
    let curEl = null;
    for (const raw of lines) {
      const line = raw.trim();
      if (!line || line.startsWith('comment') || line.startsWith('ply')) continue;
      const parts = line.split(/\s+/);
      if (parts[0] === 'format' && parts[1] !== 'binary_little_endian') {
        throw new Error('僅支援 binary_little_endian PLY 格式，收到：' + parts[1]);
      } else if (parts[0] === 'element') {
        curEl = { name: parts[1], count: parseInt(parts[2], 10) || 0, props: [], stride: 0 };
        elements.push(curEl);
      } else if (parts[0] === 'property' && curEl) {
        if (parts[1] === 'list') throw new Error('不支援頂點 list 屬性');
        const typ = parts[1], name = parts[2];
        const sz = PLY_SIZES[typ] || 4;
        curEl.props.push({ name, typ, off: curEl.stride, sz });
        curEl.stride += sz;
      }
    }

    let vOff = bodyOff;
    let vEl = null;
    for (const el of elements) {
      if (el.name === 'vertex') { vEl = el; break; }
      vOff += el.count * el.stride;
    }
    if (!vEl || vEl.count <= 0) throw new Error('PLY 中找不到 vertex 資料');

    const pmap = {};
    for (const p of vEl.props) pmap[p.name] = p;
    const req = ['x', 'y', 'z'];
    for (const r of req) if (!pmap[r]) throw new Error('PLY 缺少必要屬性：' + r);

    const dv = new DataView(buf, vOff, Math.min(buf.byteLength - vOff, vEl.count * vEl.stride));
    const totalV = Math.floor(dv.byteLength / vEl.stride);
    const hasSH = !!(pmap.f_dc_0 && pmap.f_dc_1 && pmap.f_dc_2);
    const hasRGB = !!(pmap.red && pmap.green && pmap.blue);
    const hasOp = !!pmap.opacity;
    const hasScale = !!(pmap.scale_0 && pmap.scale_1 && pmap.scale_2);
    const hasRot = !!(pmap.rot_0 && pmap.rot_1 && pmap.rot_2 && pmap.rot_3);
    const C0 = 0.28209479177387814;

    // Pass 1: filter valid splats & collect importance scores for cap budget
    const keepIdx = new Uint32Array(totalV);
    const scores = new Float32Array(totalV);
    let validN = 0;
    const pX = pmap.x, pY = pmap.y, pZ = pmap.z;
    const pOp = pmap.opacity, pS0 = pmap.scale_0, pS1 = pmap.scale_1, pS2 = pmap.scale_2;

    for (let i = 0; i < totalV; i++) {
      const base = i * vEl.stride;
      const x = readProp(dv, base + pX.off, pX.typ);
      const y = readProp(dv, base + pY.off, pY.typ);
      const z = readProp(dv, base + pZ.off, pZ.typ);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      if (Math.abs(x) > 150 || Math.abs(y) > 150 || Math.abs(z) > 180) continue;
      let alpha = 0.9;
      if (hasOp) {
        const opRaw = readProp(dv, base + pOp.off, pOp.typ);
        alpha = 1.0 / (1.0 + Math.exp(-Math.max(-12, Math.min(12, opRaw))));
      }
      if (alpha < 0.04) continue;
      let maxS = 0.02, meanS = 0.02;
      if (hasScale) {
        const s0 = Math.exp(Math.max(-9, Math.min(3, readProp(dv, base + pS0.off, pS0.typ))));
        const s1 = Math.exp(Math.max(-9, Math.min(3, readProp(dv, base + pS1.off, pS1.typ))));
        const s2 = Math.exp(Math.max(-9, Math.min(3, readProp(dv, base + pS2.off, pS2.typ))));
        maxS = Math.max(s0, s1, s2);
        if (maxS > 2.5) continue;
        meanS = Math.cbrt(s0 * s1 * s2);
      }
      keepIdx[validN] = i;
      scores[validN] = alpha * Math.min(0.4, Math.max(0.004, meanS));
      validN++;
    }

    // Select up to maxSplats via importance threshold or stride if needed
    let selIndices;
    if (validN <= maxSplats) {
      selIndices = keepIdx.subarray(0, validN);
    } else {
      // Fast quantile histogram over importance scores so dense detailed geometry wins!
      const bins = new Uint32Array(256);
      let sMax = 1e-6;
      for (let k = 0; k < validN; k++) if (scores[k] > sMax) sMax = scores[k];
      const invM = 255.0 / sMax;
      for (let k = 0; k < validN; k++) bins[Math.min(255, (scores[k] * invM) | 0)]++;
      let acc = 0, cutBin = 0;
      for (let b = 255; b >= 0; b--) {
        acc += bins[b];
        if (acc >= maxSplats) { cutBin = b; break; }
      }
      const thr = cutBin / invM;
      selIndices = new Uint32Array(maxSplats);
      let out = 0;
      for (let k = 0; k < validN && out < maxSplats; k++) {
        if (scores[k] > thr) selIndices[out++] = keepIdx[k];
      }
      const step = Math.max(1, Math.floor(validN / Math.max(1, maxSplats - out)));
      for (let k = 0; k < validN && out < maxSplats; k += step) {
        if (scores[k] <= thr) selIndices[out++] = keepIdx[k];
      }
      selIndices = selIndices.subarray(0, out);
    }

    const N = selIndices.length;
    const texW = 2048;
    const texH = Math.max(1, Math.ceil(N / texW));
    const texElems = texW * texH * 4;
    const dataPosA = new Float32Array(texElems);
    const dataCol = new Float32Array(texElems);
    const dataCovA = new Float32Array(texElems);
    const dataCovB = new Float32Array(texElems);
    const xyzOut = new Float32Array(N * 3);

    const xs = [], ys = [], zs = [];
    const sampleStep = Math.max(1, Math.floor(N / 4096));

    for (let k = 0; k < N; k++) {
      const base = selIndices[k] * vEl.stride;
      // Exact SO(3) R_x(180 deg): OpenCV (+X right, +Y down, +Z fwd) -> WebGL (+X right, +Y up, -Z fwd)!
      const px = readProp(dv, base + pX.off, pX.typ);
      const py = -readProp(dv, base + pY.off, pY.typ);
      const pz = -readProp(dv, base + pZ.off, pZ.typ);

      let alpha = 0.9;
      if (hasOp) {
        const opRaw = readProp(dv, base + pOp.off, pOp.typ);
        alpha = 1.0 / (1.0 + Math.exp(-Math.max(-12, Math.min(12, opRaw))));
      }
      let r = 0.7, g = 0.75, b = 0.8;
      if (hasSH) {
        r = Math.max(0, Math.min(1, 0.5 + C0 * readProp(dv, base + pmap.f_dc_0.off, pmap.f_dc_0.typ)));
        g = Math.max(0, Math.min(1, 0.5 + C0 * readProp(dv, base + pmap.f_dc_1.off, pmap.f_dc_1.typ)));
        b = Math.max(0, Math.min(1, 0.5 + C0 * readProp(dv, base + pmap.f_dc_2.off, pmap.f_dc_2.typ)));
      } else if (hasRGB) {
        const sc = pmap.red.typ.includes('float') ? 1.0 : (1.0 / 255.0);
        r = Math.max(0, Math.min(1, readProp(dv, base + pmap.red.off, pmap.red.typ) * sc));
        g = Math.max(0, Math.min(1, readProp(dv, base + pmap.green.off, pmap.green.typ) * sc));
        b = Math.max(0, Math.min(1, readProp(dv, base + pmap.blue.off, pmap.blue.typ) * sc));
      }

      let sx = 0.02, sy = 0.02, sz = 0.02;
      if (hasScale) {
        sx = Math.exp(Math.max(-9, Math.min(2.5, readProp(dv, base + pS0.off, pS0.typ))));
        sy = Math.exp(Math.max(-9, Math.min(2.5, readProp(dv, base + pS1.off, pS1.typ))));
        sz = Math.exp(Math.max(-9, Math.min(2.5, readProp(dv, base + pS2.off, pS2.typ))));
      }
      let qw = 1, qx = 0, qy = 0, qz = 0;
      if (hasRot) {
        const rw = readProp(dv, base + pmap.rot_0.off, pmap.rot_0.typ);
        const rx = readProp(dv, base + pmap.rot_1.off, pmap.rot_1.typ);
        const ry = readProp(dv, base + pmap.rot_2.off, pmap.rot_2.typ);
        const rz = readProp(dv, base + pmap.rot_3.off, pmap.rot_3.typ);
        // Apply R_x(180 deg) quaternion q_x=(0,1,0,0): q_gl = q_x * q_ply = (-rx, rw, -rz, ry)
        const tw = -rx, tx = rw, ty = -rz, tz = ry;
        const ql = Math.hypot(tw, tx, ty, tz) || 1;
        qw = tw / ql; qx = tx / ql; qy = ty / ql; qz = tz / ql;
      }

      // Rotation matrix R(q) * diag(sx, sy, sz) -> M, then Sigma = M * M^T
      const r00 = (1 - 2 * (qy * qy + qz * qz)) * sx;
      const r01 = (2 * (qx * qy - qw * qz)) * sy;
      const r02 = (2 * (qx * qz + qw * qy)) * sz;
      const r10 = (2 * (qx * qy + qw * qz)) * sx;
      const r11 = (1 - 2 * (qx * qx + qz * qz)) * sy;
      const r12 = (2 * (qy * qz - qw * qx)) * sz;
      const r20 = (2 * (qx * qz - qw * qy)) * sx;
      const r21 = (2 * (qy * qz + qw * qx)) * sy;
      const r22 = (1 - 2 * (qx * qx + qy * qy)) * sz;

      const s00 = r00 * r00 + r01 * r01 + r02 * r02;
      const s01 = r00 * r10 + r01 * r11 + r02 * r12;
      const s02 = r00 * r20 + r01 * r21 + r02 * r22;
      const s11 = r10 * r10 + r11 * r11 + r12 * r12;
      const s12 = r10 * r20 + r11 * r21 + r12 * r22;
      const s22 = r20 * r20 + r21 * r21 + r22 * r22;

      const o4 = k * 4, o3 = k * 3;
      xyzOut[o3] = px; xyzOut[o3 + 1] = py; xyzOut[o3 + 2] = pz;
      dataPosA[o4] = px; dataPosA[o4 + 1] = py; dataPosA[o4 + 2] = pz; dataPosA[o4 + 3] = alpha;
      dataCol[o4] = r; dataCol[o4 + 1] = g; dataCol[o4 + 2] = b; dataCol[o4 + 3] = 1.0;
      dataCovA[o4] = s00; dataCovA[o4 + 1] = s01; dataCovA[o4 + 2] = s02; dataCovA[o4 + 3] = s11;
      dataCovB[o4] = s12; dataCovB[o4 + 1] = s22;

      if (k % sampleStep === 0 && pz < -0.5 && pz > -35.0) {
        xs.push(px); ys.push(py); zs.push(pz);
      }
    }

    xs.sort((a, b) => a - b); ys.sort((a, b) => a - b); zs.sort((a, b) => a - b);
    const med = (arr, def) => arr.length ? arr[arr.length >> 1] : def;
    const cx = med(xs, 0), cy = med(ys, 0), cz = med(zs, -6.5);
    const q75 = zs.length ? Math.abs(zs[Math.floor(zs.length * 0.25)] - zs[Math.floor(zs.length * 0.75)]) : 6.0;
    return { N, totalV, texW, texH, dataPosA, dataCol, dataCovA, dataCovB, xyzOut, center: [cx, cy, cz], radius: Math.max(3.5, Math.min(18.0, q75 * 0.9)) };
  }

  function uploadScene(parsed) {
    splatCount = parsed.N;
    posXYZ = parsed.xyzOut;
    sortedIdx = new Uint32Array(splatCount);
    depthKeys = new Uint16Array(splatCount);
    for (let i = 0; i < splatCount; i++) sortedIdx[i] = i;
    lastSortDir = [99, 99, 99];

    const uploadTex = (unit, tex, arr) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, parsed.texW, parsed.texH, 0, gl.RGBA, gl.FLOAT, arr);
    };
    uploadTex(0, texPosA, parsed.dataPosA);
    uploadTex(1, texCol, parsed.dataCol);
    uploadTex(2, texCovA, parsed.dataCovA);
    uploadTex(3, texCovB, parsed.dataCovB);

    sceneCenter = parsed.center;
    sceneRadius = parsed.radius;
    window.setPreset('orig');
    overlay.classList.add('hide');
    btnDl.href = '/sharp3d/files/' + encodeURIComponent(currentFile);
    btnDl.style.display = 'inline-block';
    hudStats.textContent = `${currentFile} | ${(parsed.N/1000).toFixed(0)}k / ${(parsed.totalV/1000).toFixed(0)}k splats`;
  }

  async function loadPlyFile(filename) {
    currentFile = filename;
    document.getElementById('btnScene0').classList.toggle('active', filename === 'slot6_lot_3cars.ply');
    document.getElementById('btnScene1').classList.toggle('active', filename === 'slot6_lot_redsuv_stalls.ply');
    overlay.classList.remove('hide');
    ovTitle.textContent = '下載並解析 3DGS 模型中...';
    ovDesc.innerHTML = '檔案：<code>' + filename + '</code>';
    ovProg.style.width = '18%';
    try {
      const resp = await fetch('/sharp3d/files/' + encodeURIComponent(filename), { cache: 'no-store' });
      if (!resp.ok) throw new Error('HTTP ' + resp.status);
      const total = parseInt(resp.headers.get('content-length') || '0', 10);
      let buf;
      if (resp.body && total > 0) {
        const reader = resp.body.getReader();
        const chunks = [];
        let got = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          got += value.byteLength;
          ovProg.style.width = Math.min(82, Math.round(15 + 67 * (got / total))) + '%';
          ovDesc.textContent = `下載 ${filename}：${(got / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`;
        }
        const merged = new Uint8Array(got);
        let pos = 0;
        for (const c of chunks) { merged.set(c, pos); pos += c.byteLength; }
        buf = merged.buffer;
      } else {
        buf = await resp.arrayBuffer();
      }
      ovProg.style.width = '88%';
      ovDesc.textContent = '建立 3D 高斯協方差矩陣與 GPU 紋理中...';
      await new Promise(r => setTimeout(r, 20));
      const maxSplats = parseInt(selCap.value, 10) || 400000;
      const parsed = parse3DGSPLY(buf, maxSplats);
      ovProg.style.width = '100%';
      uploadScene(parsed);
    } catch (err) {
      ovTitle.textContent = '⏳ 等待 L4 產生 .ply 模型';
      ovDesc.innerHTML = `目前尚未找到 <code>${filename}</code>（${err.message}）。L4 完成後將自動載入，本頁每 10 秒自動檢查一次。`;
      ovProg.style.width = '0%';
    }
  }

  let availablePlys = [];
  let waitTimer = null;
  window.pollAndLoad = async (force) => {
    try {
      const r = await fetch('/api/sharp3d/list', { cache: 'no-store' });
      const data = await r.json();
      const plys = (data.files || []).filter(f => f.ext === '.ply');
      availablePlys = plys.map(f => f.name);
      const extras = availablePlys.filter(n => n !== 'slot6_lot_3cars.ply' && n !== 'slot6_lot_redsuv_stalls.ply');
      if (extras.length > 0) {
        selExtra.style.display = 'inline-block';
        selExtra.innerHTML = '<option value="">其他 PLY...</option>' + extras.map(n => `<option value="${n}">${n}</option>`).join('');
      }
      if (availablePlys.length > 0) {
        if (waitTimer) { clearInterval(waitTimer); waitTimer = null; }
        const target = availablePlys.includes(currentFile) ? currentFile : availablePlys[0];
        if (force || splatCount === 0) await loadPlyFile(target);
      } else {
        ovTitle.textContent = '⏳ L4 正在產生 Slot 6 3DGS 模型 (.ply)';
        ovDesc.innerHTML = '目前 <code>sharp_3d_models/</code> 尚無 <code>.ply</code> 檔案。雲端 L4 完成後將自動載入 3D 停車場，無須手動重整。';
        ovProg.style.width = '10%';
        if (!waitTimer) waitTimer = setInterval(() => window.pollAndLoad(false), 10000);
      }
    } catch (e) {
      ovTitle.textContent = '無法連線至區網清單 API';
      ovDesc.textContent = String(e);
    }
  };
  window.selectScene = (name) => loadPlyFile(name);
  window.reloadCurrent = () => { if (availablePlys.includes(currentFile)) loadPlyFile(currentFile); };

  // Pointer + Touch Orbit / Pan / Zoom
  const ptrs = new Map();
  let lastPinchDist = 0, lastPinchMid = null;
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('pointerdown', e => {
    canvas.setPointerCapture(e.pointerId);
    ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY, btn: e.button });
    if (ptrs.size === 2) {
      const [a, b] = [...ptrs.values()];
      lastPinchDist = Math.hypot(a.x - b.x, a.y - b.y);
      lastPinchMid = [(a.x + b.x) * 0.5, (a.y + b.y) * 0.5];
    }
  });
  canvas.addEventListener('pointermove', e => {
    if (!ptrs.has(e.pointerId)) return;
    const prev = ptrs.get(e.pointerId);
    const dx = e.clientX - prev.x, dy = e.clientY - prev.y;
    ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY, btn: prev.btn });

    if (ptrs.size === 1) {
      if (prev.btn === 2 || e.shiftKey) {
        const vp = buildViewProj(canvas.width || 1, canvas.height || 1);
        const k = cam.dist * 0.0016;
        cam.tx -= (vp.right[0] * dx - vp.up[0] * dy) * k;
        cam.ty -= (vp.right[1] * dx - vp.up[1] * dy) * k;
        cam.tz -= (vp.right[2] * dx - vp.up[2] * dy) * k;
      } else {
        cam.yaw -= dx * 0.0065;
        cam.pitch = Math.max(-1.48, Math.min(1.48, cam.pitch + dy * 0.0065));
      }
    } else if (ptrs.size === 2) {
      const [a, b] = [...ptrs.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      const mid = [(a.x + b.x) * 0.5, (a.y + b.y) * 0.5];
      if (lastPinchDist > 4) {
        cam.dist = Math.max(0.6, Math.min(60.0, cam.dist * (lastPinchDist / Math.max(4, d))));
      }
      if (lastPinchMid) {
        const pdx = mid[0] - lastPinchMid[0], pdy = mid[1] - lastPinchMid[1];
        const vp = buildViewProj(canvas.width || 1, canvas.height || 1);
        const k = cam.dist * 0.0016;
        cam.tx -= (vp.right[0] * pdx - vp.up[0] * pdy) * k;
        cam.ty -= (vp.right[1] * pdx - vp.up[1] * pdy) * k;
        cam.tz -= (vp.right[2] * pdx - vp.up[2] * pdy) * k;
      }
      lastPinchDist = d;
      lastPinchMid = mid;
    }
  });
  const endPtr = e => { ptrs.delete(e.pointerId); if (ptrs.size < 2) { lastPinchDist = 0; lastPinchMid = null; } };
  canvas.addEventListener('pointerup', endPtr);
  canvas.addEventListener('pointercancel', endPtr);
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    cam.dist = Math.max(0.6, Math.min(60.0, cam.dist * Math.exp(e.deltaY * 0.0012)));
  }, { passive: false });

  let frames = 0, lastFpsTs = performance.now();
  function renderLoop(now) {
    requestAnimationFrame(renderLoop);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w; canvas.height = h;
      gl.viewport(0, 0, w, h);
    }
    gl.clearColor(0.035, 0.047, 0.086, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!splatCount) return;

    const { view, proj, fxPx, fyPx } = buildViewProj(w, h);
    sortSplats(view);

    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(prog);
    gl.bindVertexArray(vao);
    gl.uniformMatrix4fv(uLoc.view, false, view);
    gl.uniformMatrix4fv(uLoc.proj, false, proj);
    gl.uniform2f(uLoc.focal, fxPx, fyPx);
    gl.uniform2f(uLoc.viewport, w, h);
    gl.uniform1f(uLoc.splatScale, splatScale);
    gl.uniform1f(uLoc.gammaPow, gammaMode === 0 ? 1.0 : (gammaMode === 1 ? (1.0 / 2.2) : 1.25));
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, splatCount);

    frames++;
    if (now - lastFpsTs >= 1000) {
      const fps = Math.round(frames * 1000 / (now - lastFpsTs));
      hudStats.textContent = `${currentFile} | ${(splatCount/1000).toFixed(0)}k splats | ${fps} FPS`;
      frames = 0; lastFpsTs = now;
    }
  }

  window.pollAndLoad(true);
  requestAnimationFrame(renderLoop);
})();
</script>
</body>
</html>
"""


@app.get("/api/sharp3d/list")
async def api_sharp3d_list() -> JSONResponse:
    files = _sharp3d_list_files()
    return JSONResponse(
        {
            "ok": True,
            "viewerReady": any(f["name"] == "slot6_sharp_3d_viewer.html" for f in files),
            "plyCount": sum(1 for f in files if f["ext"] == ".ply"),
            "files": files,
        },
        headers={"Cache-Control": "no-store"},
    )


@app.get("/sharp3d", response_class=HTMLResponse)
@app.get("/sharp3d/", response_class=HTMLResponse)
async def sharp3d_viewer_page() -> HTMLResponse:
    SHARP3D_DIR.mkdir(parents=True, exist_ok=True)
    root = SHARP3D_DIR.resolve()
    viewer_path = (root / "slot6_sharp_3d_viewer.html").resolve()
    try:
        viewer_path.relative_to(root)
    except ValueError:
        return HTMLResponse(_render_sharp3d_waiting_html(), headers={"Cache-Control": "no-store"})
    if viewer_path.exists() and viewer_path.is_file():
        return HTMLResponse(
            viewer_path.read_text(encoding="utf-8", errors="replace"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )
    return HTMLResponse(
        _render_sharp3d_waiting_html(),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/sharp3d/gs", response_class=HTMLResponse)
async def sharp3d_gs_viewer_page() -> HTMLResponse:
    return HTMLResponse(SHARP3D_GS_HTML, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


@app.get("/sharp3d/files/{filename}")
async def sharp3d_file(filename: str) -> Response:
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or not SHARP3D_NAME_RE.fullmatch(filename)
    ):
        return JSONResponse({"ok": False, "error": "Invalid filename"}, status_code=400)
    ext = Path(filename).suffix.lower()
    if ext not in SHARP3D_ALLOWED_EXTS:
        return JSONResponse({"ok": False, "error": "Extension not allowed"}, status_code=400)
    root = SHARP3D_DIR.resolve()
    fpath = (root / filename).resolve()
    try:
        fpath.relative_to(root)
    except ValueError:
        return JSONResponse({"ok": False, "error": "Path outside SHARP3D_DIR"}, status_code=400)
    if not fpath.exists() or not fpath.is_file():
        return JSONResponse({"ok": False, "error": "File not found"}, status_code=404)
    media_type = SHARP3D_MEDIA_TYPES.get(ext, "application/octet-stream")
    return FileResponse(path=str(fpath), media_type=media_type, headers={"Cache-Control": "no-store"})


BEV3D_HTML = r"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>🧊 3D Occupancy Voxel (64×112×8 · SharpDepth V2 + FlashOcc V4) — PS5 AI Studio</title>
<style>
:root{
  --bg:#060b14;--panel:#0c1424;--bd:#1e304d;--txt:#e2e8f0;--mut:#94a3b8;
  --cyan:#22d3ee;--green:#22c55e;--amber:#f59e0b;--red:#f87171;--mag:#e879f9;--violet:#a78bfa;
}
*{box-sizing:border-box;margin:0;padding:0;}
html,body{width:100%;height:100%;background:var(--bg);color:var(--txt);font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",sans-serif;overflow:hidden;}
.app{display:flex;flex-direction:column;width:100%;height:100%;}
.topbar{
  display:flex;align-items:center;flex-wrap:wrap;gap:6px;padding:7px 10px;
  background:rgba(10,17,31,.96);border-bottom:1px solid var(--bd);flex-shrink:0;
}
body.embed .nav-full{display:none !important;}
body:not(.show-hud) .hint-overlay,
body:not(.show-hud) .hud-tc,
body:not(.show-hud) .hud-tr,
body:not(.show-hud) .hud-bl{display:none !important;}
body.clean .topbar,
body.clean .ctrlbar,
body.clean .legend,
body.clean .hint-overlay,
body.clean .hud-tc,
body.clean .hud-tr,
body.clean .hud-bl,
body.clean .idle-cta-wrap,
body.clean .bm-topbar,
body.clean .bm-stream-wrap,
body.clean .bm-bev-bar,
body.clean .bm-2up{display:none !important;}
body.clean .stage{flex:1;min-height:0;height:100%;}
body.compact .ctrlbar{padding:4px 6px;gap:4px;}
body.compact .btn{padding:2px 6px;font-size:10.5px;}
body.compact .pill{padding:2px 6px;font-size:10px;}
body.compact .hint-overlay{display:none !important;}
body.compact .hud-chip{padding:2px 6px;font-size:9px;}
body.compact .hud-tr{top:6px;right:6px;gap:2px;}
body.compact .hud-tc{top:6px;}
body.compact .hud-bl .hud-extra{display:none;}
body.compact .legend{flex-wrap:nowrap;overflow-x:auto;padding:4px 8px;gap:8px;-webkit-overflow-scrolling:touch;}
body.compact .lg-item{font-size:10px;}
body.compact .lg-en{display:none;}
.idle-cta-wrap{display:none !important;}
.btn.perc-cta{background:linear-gradient(135deg,#0c4a6e,#0e7490);border-color:#22d3ee;color:#e0f2fe;}
.btn.perc-cta.hidden{display:none !important;}

/* Standalone /bev3d Mobile Unified Single-Screen Layout (<= 820px, non-embed) */
.bm-topbar,.bm-stream-wrap,.bm-bev-bar,.bm-2up{display:none;}
.bm-topbar{align-items:center;gap:6px;height:34px;padding:0 8px;background:#0c1424;border:1px solid #1e2d48;border-radius:8px;position:relative;z-index:60;flex-shrink:0;}
.bm-back{text-decoration:none;color:#94a3b8;font-size:13px;font-weight:900;padding:2px 5px;border-radius:6px;background:#132038;border:1px solid #263a5c;line-height:1;}
.bm-dot{width:8px;height:8px;border-radius:999px;background:#64748b;flex-shrink:0;}
.bm-dot.live{background:#22c55e;box-shadow:0 0 8px rgba(34,197,94,.75);}
.bm-dot.idle{background:#f59e0b;box-shadow:0 0 8px rgba(245,158,11,.65);}
.bm-fps{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;font-weight:800;color:#e2e8f0;font-variant-numeric:tabular-nums;white-space:nowrap;}
.bm-eng{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:10px;font-weight:900;color:#c4b5fd;background:rgba(91,33,182,.35);border:1px solid rgba(167,139,250,.55);border-radius:999px;padding:1.5px 6px;white-space:nowrap;}
.bm-perc-pill{display:inline-flex;align-items:center;padding:2px 9px;height:24px;border-radius:999px;background:linear-gradient(135deg,#0c4a6e,#0e7490);border:1px solid #22d3ee;color:#e0f2fe;font-size:11px;font-weight:800;white-space:nowrap;cursor:pointer;}
.bm-perc-pill.hidden{display:none !important;}
.bm-more-btn{width:28px;height:24px;padding:0;display:inline-flex;align-items:center;justify-content:center;border-radius:6px;background:#132038;border:1px solid #2b4064;color:#cbd5e1;font-size:14px;font-weight:900;line-height:1;cursor:pointer;}
.bm-menu{display:none;position:absolute;top:38px;right:0;min-width:210px;background:rgba(10,17,31,.98);border:1px solid #294166;border-radius:10px;padding:8px;box-shadow:0 12px 30px rgba(0,0,0,.65);z-index:80;flex-direction:column;gap:6px;}
.bm-menu.open{display:flex;}
.bm-menu-row{display:grid;grid-template-columns:1fr 1fr;gap:5px;}
.bm-menu button,.bm-menu a{display:flex;align-items:center;justify-content:center;gap:4px;padding:6px 8px;border-radius:7px;font-size:11.5px;font-weight:800;text-decoration:none;background:#132038;border:1px solid #2a4063;color:#e2e8f0;white-space:nowrap;cursor:pointer;}
.bm-menu button.on{background:#0c4a6e;border-color:#22d3ee;color:#e0f2fe;}
.bm-stream-wrap{width:100%;aspect-ratio:16/9;max-height:225px;background:#020617;border:1px solid #1e2d48;border-radius:8px;overflow:hidden;flex-shrink:0;}
.bm-stream-wrap canvas{width:100%;height:100%;display:block;object-fit:contain;}
.bm-bev-shell{display:contents;}
.bm-bev-bar{align-items:center;justify-content:space-between;gap:6px;height:24px;padding:0 7px;background:#0a1222;border-bottom:1px solid #1a2842;flex-shrink:0;}
.bm-bev-lbl{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:10.5px;font-weight:900;color:#67e8f9;letter-spacing:.2px;}
.bm-bev-chips{display:flex;align-items:center;gap:4px;}
.bm-chip{height:18px;padding:0 7px;border-radius:5px;background:#111d33;border:1px solid #263a5c;color:#94a3b8;font-size:10px;font-weight:800;line-height:1;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;}
.bm-chip.on{background:#0c4a6e;border-color:#22d3ee;color:#e0f2fe;}
.bm-2up{grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;width:100%;flex-shrink:0;}
.bm-tile{background:#060c18;border:1px solid #1e2d48;border-radius:8px;overflow:hidden;cursor:pointer;display:flex;flex-direction:column;}
.bm-tile.expanded{grid-column:1 / -1;border-color:#22d3ee;}
.bm-tile-hd{height:22px;padding:0 7px;background:#0a1222;border-bottom:1px solid #1a2842;display:flex;align-items:center;justify-content:space-between;font-size:10.5px;font-weight:800;color:#cbd5e1;flex-shrink:0;}
.bm-tile-ic{font-size:10px;color:#64748b;}
.bm-tile.expanded .bm-tile-ic{color:#22d3ee;}
.bm-tile-box{width:100%;aspect-ratio:16/9;background:#040812;overflow:hidden;}
.bm-tile-box canvas{width:100%;height:100%;display:block;object-fit:contain;}
.brand{font-weight:900;font-size:13px;color:#cffafe;letter-spacing:.2px;white-space:nowrap;}
.nav-link{
  text-decoration:none;background:#101d34;border:1px solid #284166;color:#cbd5e1;
  border-radius:7px;padding:4px 9px;font-size:11.5px;font-weight:800;white-space:nowrap;
}
.nav-link:hover{background:#182b4d;color:#fff;border-color:var(--cyan);}
.pill{
  display:inline-flex;align-items:center;gap:4px;padding:3px 8px;border-radius:999px;
  font-size:11px;font-weight:800;border:1px solid #243859;background:#091224;color:#cbd5e1;
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums;white-space:nowrap;
}
.pill.live{border-color:rgba(34,197,94,.55);background:rgba(20,83,45,.32);color:#86efac;}
.pill.idle{border-color:rgba(245,158,11,.5);background:rgba(120,53,15,.28);color:#fde68a;}
.pill.err{border-color:rgba(248,113,113,.55);background:rgba(127,29,29,.35);color:#fecaca;}
.pill.sharp{border-color:rgba(167,139,250,.65);background:rgba(76,29,149,.32);color:#ddd6fe;}
.spacer{flex:1;}
.ctrlbar{
  display:flex;align-items:center;flex-wrap:wrap;gap:5px;padding:5px 10px;
  background:#091120;border-bottom:1px solid #16253f;flex-shrink:0;
}
.btn{
  background:#122038;border:1px solid #294166;color:#e2e8f0;border-radius:7px;
  padding:4px 8px;font-size:11px;font-weight:800;cursor:pointer;white-space:nowrap;
  transition:background .12s,border-color .12s,color .12s;
}
.btn:hover{background:#1a2f52;border-color:#38bdf8;}
.btn.on{background:#0c4a6e;border-color:var(--cyan);color:#e0f2fe;}
.btn.sharp-on{background:rgba(91,33,182,.45);border-color:#a78bfa;color:#ede9fe;}
.btn:disabled{opacity:.55;cursor:wait;}
.stage{position:relative;flex:1;min-height:180px;overflow:hidden;background:radial-gradient(circle at 50% 42%,#0e192e 0%,#050912 78%);}
#bevCanvas{width:100%;height:100%;display:block;touch-action:none;cursor:grab;}
#bevCanvas.dragging{cursor:grabbing;}
.hud-bl{
  position:absolute;left:10px;bottom:10px;display:flex;flex-wrap:wrap;gap:5px;pointer-events:none;max-width:calc(100% - 20px);
}
.hud-tr{
  position:absolute;right:10px;top:10px;display:flex;flex-direction:column;align-items:flex-end;gap:4px;pointer-events:none;
}
.hud-tc{
  position:absolute;left:50%;top:10px;transform:translateX(-50%);display:flex;align-items:center;gap:6px;pointer-events:none;z-index:4;
}
.hud-heading{
  background:rgba(6,22,36,.88);backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px);
  border:1px solid rgba(56,189,248,.68);border-radius:999px;padding:3px 11px;
  font-size:11px;font-weight:900;color:#7dd3fc;letter-spacing:.3px;white-space:nowrap;
  box-shadow:0 0 12px rgba(56,189,248,.22);
}
.hud-heading.foot{
  border-color:rgba(52,211,153,.72);color:#6ee7b7;box-shadow:0 0 12px rgba(52,211,153,.24);
}
.hud-target{
  background:rgba(20,14,6,.90);backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px);
  border:1px solid rgba(250,204,21,.82);border-radius:999px;padding:3px 11px;
  font-size:11px;font-weight:900;color:#fde047;letter-spacing:.2px;white-space:nowrap;
  box-shadow:0 0 12px rgba(250,204,21,.28);
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums;
}
.hud-target.kind-waypoint{
  background:rgba(6,22,36,.90);border-color:rgba(34,211,238,.85);color:#67e8f9;box-shadow:0 0 12px rgba(34,211,238,.28);
}
.hud-target.kind-paynspray{
  background:rgba(36,8,34,.90);border-color:rgba(232,121,249,.88);color:#f5d0fe;box-shadow:0 0 12px rgba(232,121,249,.32);
}
.hud-chip{
  background:rgba(7,13,25,.84);backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px);
  border:1px solid rgba(45,70,112,.75);border-radius:7px;padding:3px 8px;
  font-size:10.5px;font-weight:700;color:#cbd5e1;
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums;
}
.hud-chip.sharp{border-color:rgba(167,139,250,.55);color:#ddd6fe;}
.hud-chip.fo{border-color:rgba(34,211,238,.48);color:#cffafe;}
.hint-overlay{
  position:absolute;left:10px;top:10px;background:rgba(7,13,25,.76);border:1px solid rgba(38,60,96,.65);
  border-radius:7px;padding:3px 8px;font-size:10.5px;color:#94a3b8;pointer-events:none;
}
.idle-cta-wrap{
  position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);
  z-index:6;display:none;pointer-events:auto;
}
.idle-cta-btn{
  display:inline-flex;align-items:center;gap:8px;padding:10px 18px;border-radius:999px;
  background:rgba(10,20,38,.88);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);
  border:1px solid rgba(56,189,248,.68);color:#e0f2fe;font-size:12.5px;font-weight:800;
  cursor:pointer;box-shadow:0 8px 28px rgba(0,0,0,.55),0 0 18px rgba(34,211,238,.22);
  transition:transform .12s,background .15s,border-color .15s;white-space:nowrap;
}
.idle-cta-btn:hover{background:rgba(14,42,74,.94);border-color:#67e8f9;transform:scale(1.02);}
.idle-cta-btn:active{transform:scale(0.99);}
.idle-cta-btn:disabled{opacity:.7;cursor:wait;}
body.compact .idle-cta-btn{padding:7px 13px;font-size:11px;}
.legend{
  display:flex;align-items:center;flex-wrap:wrap;gap:6px 12px;padding:7px 12px;
  background:#0a1222;border-top:1px solid var(--bd);flex-shrink:0;
}
.lg-title{font-size:10.5px;font-weight:900;color:#7dd3fc;letter-spacing:.4px;padding-right:6px;border-right:1px solid #223454;}
.lg-item{display:inline-flex;align-items:center;gap:5px;font-size:11px;font-weight:700;color:#dce6f2;white-space:nowrap;}
.lg-sw{width:13px;height:13px;border-radius:3px;flex-shrink:0;border:1px solid rgba(255,255,255,.28);}
.lg-sw.hollow{background:#060b14;border:2px solid #22c55e;}
.lg-en{color:#8fa6c2;font-size:10px;font-weight:700;}
@media(max-width:820px){
  body:not(.embed):not(.clean){overflow-x:hidden;overflow-y:auto;height:auto;min-height:100%;}
  body:not(.embed):not(.clean) .app{height:auto;min-height:100vh;padding:5px 7px calc(8px + env(safe-area-inset-bottom));gap:5px;max-width:100vw;overflow-x:hidden;}
  body:not(.embed):not(.clean) .topbar,
  body:not(.embed):not(.clean) .ctrlbar,
  body:not(.embed):not(.clean) .legend{display:none !important;}
  body:not(.embed):not(.clean) .bm-topbar{display:flex !important;}
  body:not(.embed):not(.clean) .bm-stream-wrap{display:block !important;}
  body:not(.embed):not(.clean) .bm-bev-shell{display:flex !important;flex-direction:column;border:1px solid rgba(34,211,238,.42);border-radius:8px;overflow:hidden;background:#060b14;flex-shrink:0;}
  body:not(.embed):not(.clean) .bm-bev-bar{display:flex !important;}
  body:not(.embed):not(.clean) .stage{flex:none !important;height:clamp(235px,38vh,360px);height:clamp(235px,38dvh,360px);min-height:0 !important;}
  body:not(.embed):not(.clean) .bm-2up{display:grid !important;}
  body:not(.embed):not(.clean) .hint-overlay{display:none !important;}
}
</style>
</head>
<body>
<div class="app">
  <!-- ULTRA-THIN 1-LINE MOBILE TOP BAR (Standalone /bev3d <= 820px) -->
  <div class="bm-topbar" id="bevMobTop">
    <a class="bm-back" href="/" aria-label="回主畫面">←</a>
    <span class="bm-dot" id="bevMobDot"></span>
    <span class="bm-fps" id="bevMobFps">0 FPS</span>
    <span class="bm-eng" id="bevMobEng">V2+V4</span>
    <div class="spacer"></div>
    <button type="button" class="bm-perc-pill" id="bevMobPercBtn" onclick="startPerceptionOnly()">開啟感知</button>
    <button type="button" class="bm-more-btn" id="bevMobMenuBtn" onclick="toggleBevMobMenu(event)" aria-label="更多控制">⋯</button>
    <div class="bm-menu" id="bevMobMenu">
      <div class="bm-menu-row">
        <button type="button" id="bevMobHudBtn" onclick="toggleHud();closeBevMobMenu();">📊 資訊</button>
        <button type="button" id="bevMobSharpBtn" class="on" onclick="toggleSharpDepthV2();closeBevMobMenu();">⚡ V2_SHARP</button>
      </div>
      <div class="bm-menu-row">
        <button type="button" id="bevMobOvBtn" class="on" onclick="toggleOverhead();closeBevMobMenu();">🏢 高架</button>
        <button type="button" id="bevMobArcBtn" class="on" onclick="toggleArcs();closeBevMobMenu();">↪ 弧線</button>
      </div>
      <div class="bm-menu-row">
        <a href="/">🏠 主畫面</a>
        <a href="/hfsm">🧭 HFSM</a>
      </div>
      <div class="bm-menu-row">
        <a href="/scoreboard">🏆 計分板</a>
        <a href="/sharp3d">✨ SHARP</a>
      </div>
    </div>
  </div>

  <!-- MOBILE UNIFIED PS5 LIVE STREAM (16:9, ZERO TEXT OVER PIXELS) -->
  <div class="bm-stream-wrap" id="bevMobStreamWrap">
    <canvas id="bevMobStreamCv"></canvas>
  </div>

  <div class="topbar nav-full">
    <a class="nav-link" href="/">← 主控制台</a>
    <a class="nav-link" href="/scoreboard" style="border-color:#38bdf8;color:#e0f2fe;">🏆 30分計分板</a>
    <a class="nav-link" href="/sharp3d" style="border-color:#34d399;color:#d1fae5;">✨ SHARP 3D</a>
    <span class="brand">🧊 3D Occupancy Voxel (64×112×8 · SharpDepth V2 + FlashOcc V4)</span>
    <div class="spacer"></div>
    <span class="pill idle" id="topStatePill">⚪ 連線中...</span>
    <span class="pill sharp" id="topDepthPill">⚡ --</span>
    <span class="pill" id="topGpuPill">GPU -- ms</span>
    <span class="pill" id="topAnePill">FlashOcc V4 --</span>
  </div>

  <div class="ctrlbar">
    <button type="button" class="btn on" id="btnMode3d" onclick="setCameraPreset('follow')" title="即時車頭/步行俯仰跟隨視角">🧊 3D 跟隨</button>
    <button type="button" class="btn" id="btnModeIso" onclick="setCameraPreset('iso45')" title="45° 等角立體視角">📐 等角 45°</button>
    <button type="button" class="btn" id="btnMode2d" onclick="setCameraPreset('top2d')" title="2D 正上鳥瞰視角">🦅 2D 鳥瞰</button>
    <button type="button" class="btn" id="btnResetFollow" onclick="resetCamera()" title="重置視角並恢復即時跟隨（亦可雙擊畫面）">↺ 重置</button>
    <button type="button" class="btn on" id="btnOverhead" onclick="toggleOverhead()">🏢 高架: ON</button>
    <button type="button" class="btn on" id="btnArcs" onclick="toggleArcs()">↪ 弧線: ON</button>
    <button type="button" class="btn on" id="btnBrick" onclick="toggleBrickSeams()" title="切換 0.35m 水平磚層紋理">🌊 磚層紋理</button>
    <button type="button" class="btn sharp-on" id="btnSharpV2" onclick="toggleSharpDepthV2()" title="切換深度引擎 SharpDepthM4_V2 / DAV2">⚡ V2_SHARP</button>
    <button type="button" class="btn" id="btnToggleHud" onclick="toggleHud()" title="顯示或隱藏畫面疊層技術資訊">📊 資訊</button>
    <button type="button" class="btn" id="btnPause" onclick="togglePause()">⏸ 暫停</button>
    <button type="button" class="btn perc-cta hidden" id="btnCtrlPerc" onclick="startPerceptionOnly()" title="僅開啟感知推論（不啟動 AI）">👁️ 開啟感知</button>
    <div class="spacer"></div>
    <span class="pill idle" id="embStatePill">⚪ 連線中</span>
    <span class="pill sharp" id="embDepthPill">⚡ --</span>
    <span class="pill" id="embGpuPill">GPU -- ms</span>
    <span class="pill" id="embAnePill">V4 --</span>
    <span class="pill" id="embFpsPill">-- Hz</span>
  </div>

  <div class="bm-bev-shell">
    <div class="bm-bev-bar" id="bevMobBevBar">
      <span class="bm-bev-lbl">BEV 3D</span>
      <div class="bm-bev-chips">
        <button type="button" class="bm-chip on" id="bevMobBtn3d" onclick="setCameraPreset('follow')">立體</button>
        <button type="button" class="bm-chip" id="bevMobBtn2d" onclick="setCameraPreset('top2d')">俯視</button>
        <button type="button" class="bm-chip" id="bevMobBtnReset" onclick="resetCamera()" aria-label="重置視角">↺</button>
      </div>
    </div>
    <div class="stage" id="stage">
      <canvas id="bevCanvas"></canvas>
      <div class="hint-overlay" id="hintBox">左鍵拖曳旋轉 • 滾輪縮放 • 右鍵 / Shift+拖曳平移 • 雙擊重置跟隨</div>
      <div class="hud-tc">
        <span class="hud-heading" id="hudHeading">🚗 ▲ 鏡頭前方 · 車頭視角朝上</span>
        <span class="hud-target" id="hudTarget" style="display:none;">🎯 --</span>
      </div>
      <div class="idle-cta-wrap" id="idleCtaWrap">
        <button type="button" class="idle-cta-btn" id="btnStartPerception" onclick="startPerceptionOnly()">👁️ 感知休眠中 — 點此開啟感知（僅感知、不啟動 AI）</button>
      </div>
      <div class="hud-tr">
        <span class="hud-chip" id="hudVer">BEV -- | Depth -- | zMask --</span>
        <span class="hud-chip sharp" id="hudSharp">SharpDepth V2: --ms · --Hz · valid --% · ceil抑制 --</span>
        <span class="hud-chip fo" id="hudFlashOcc">FlashOcc V4: --ms · cars -- · stripes -- · poles --</span>
        <span class="hud-chip" id="hudCounts">Static -- | Road -- | Dyn -- | Ov -- | Par --</span>
        <span class="hud-chip" id="hudClear">Fwd --m | L --m | R --m | Rev --m</span>
      </div>
      <div class="hud-bl">
        <span class="hud-chip" id="hudEngine">Renderer: init...</span>
        <span class="hud-chip hud-extra" id="hudMeta">64×112×8 · -12..+32m × ±12m (0.35m/layer)</span>
      </div>
    </div>
  </div>

  <!-- MOBILE UNIFIED 2-UP MODEL STRIP (50% | 50%, TAP TO EXPAND, ZERO OVERLAY TEXT) -->
  <div class="bm-2up" id="bevMob2Up">
    <div class="bm-tile" id="bevMobTileDepth" onclick="toggleBevMobTile(this)">
      <div class="bm-tile-hd"><span>深度</span><span class="bm-tile-ic">⤢</span></div>
      <div class="bm-tile-box"><canvas id="bevMobDepthCv"></canvas></div>
    </div>
    <div class="bm-tile" id="bevMobTileSeg" onclick="toggleBevMobTile(this)">
      <div class="bm-tile-hd"><span>語意</span><span class="bm-tile-ic">⤢</span></div>
      <div class="bm-tile-box"><canvas id="bevMobSegCv"></canvas></div>
    </div>
  </div>

  <!-- Color Legend Swatch Bar (1:1 Native Metal V3MetalBEVVoxel3DRenderer RGB Parity) -->
  <div class="legend" aria-label="BEV 3D 色彩圖例">
    <span class="lg-title">圖例 LEGEND</span>
    <span class="lg-item"><span class="lg-sw" style="background:#13543a;border-color:#227a52;"></span>可行駛路面 <span class="lg-en">Road</span></span>
    <span class="lg-item"><span class="lg-sw" style="background:#f0f7ff;"></span>停車白線 <span class="lg-en">Stripe (49)</span></span>
    <span class="lg-item"><span class="lg-sw" style="background:#1a8f7a;border-color:#3ddbb8;"></span>已走軌跡 <span class="lg-en">Walked (48)</span></span>
    <span class="lg-item"><span class="lg-sw" style="background:#dc2e42;border-color:#ff8594;"></span>靜態牆柱 <span class="lg-en">Wall/Pillar</span></span>
    <span class="lg-item"><span class="lg-sw" style="background:#f59e0b;border-color:#fde68a;"></span>動態車人 <span class="lg-en">Dynamic</span></span>
    <span class="lg-item"><span class="lg-sw" style="background:linear-gradient(135deg,#2ee8ff,#d946ef);border-color:#f0abfc;"></span>視差柱體 <span class="lg-en">Parallax</span></span>
    <span class="lg-item"><span class="lg-sw" style="background:#1fccbd;border-color:#80fff0;"></span>低矮路緣 <span class="lg-en">Low Curb</span></span>
    <span class="lg-item"><span class="lg-sw" style="background:#5257bd;border-color:#9ea8ff;"></span>建物先驗 <span class="lg-en">Building</span></span>
    <span class="lg-item"><span class="lg-sw" style="background:#f524cc;border-color:#ff9ef5;"></span>L5 接觸鎖定 <span class="lg-en">L5 Lock</span></span>
    <span class="lg-item"><span class="lg-sw" style="background:rgba(56,214,255,.52);border-color:#aef5ff;"></span>高架頂層 <span class="lg-en">Overhead</span></span>
    <span class="lg-item"><span class="lg-sw" style="background:#1a7af5;border-color:#6bd1ff;"></span>水域 <span class="lg-en">Water</span></span>
    <span class="lg-item"><span class="lg-sw hollow"></span>自車/步行 <span class="lg-en">Ego</span></span>
    <span class="lg-item"><span class="lg-sw" style="background:#facc15;border-color:#fef08a;"></span>▲ L 朝向 <span class="lg-en">L-Face</span></span>
    <span class="lg-item"><span class="lg-sw" style="background:rgba(56,189,248,.52);border-color:#38bdf8;"></span>▽ R 視錐 <span class="lg-en">R-FOV</span></span>
    <span class="lg-item"><span class="lg-sw" style="background:linear-gradient(90deg,#10f5a0,#22e6d8);border-color:#a7f3d0;"></span>≋ 規劃路徑 <span class="lg-en">Path</span></span>
    <span class="lg-item"><span class="lg-sw" style="background:linear-gradient(135deg,#facc15,#22d3ee,#e879f9);border-color:#fef08a;"></span>鎖定目標 <span class="lg-en">Beacon</span></span>
  </div>
</div>

<script>
(() => {
  const params = new URLSearchParams(window.location.search);
  const isEmbed = params.get('embed') === '1';
  const isCompact = params.get('compact') === '1';
  const isClean = params.get('clean') === '1';
  if (isEmbed) document.body.classList.add('embed');
  if (isCompact) document.body.classList.add('compact');
  if (isClean) document.body.classList.add('clean');

  if (!isEmbed) {
    ['embStatePill', 'embDepthPill', 'embGpuPill', 'embAnePill'].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.style.display = 'none';
    });
  }

  // Exact BEV V3.6/V3.7/V3.8x 112x64 dual-resolution cell geometry (matches V3MetalBEVOccupancySensor.swift 1:1!)
  const BEV_H = 112, BEV_W = 64, Z_BINS = 8, DZ_M = 0.35;
  const BEV_CELLS = BEV_H * BEV_W;
  const ROW_FWD = new Float32Array(BEV_H);
  const ROW_DFWD = new Float32Array(BEV_H);
  const COL_LAT = new Float32Array(BEV_W);
  const COL_DLAT = new Float32Array(BEV_W);
  for (let r = 0; r < 48; r++) { ROW_FWD[r] = 32.0 - (r + 0.5) * 0.50; ROW_DFWD[r] = 0.50; }
  for (let r = 0; r < 48; r++) { ROW_FWD[48 + r] = 8.0 - (r + 0.5) * 0.25; ROW_DFWD[48 + r] = 0.25; }
  for (let r = 0; r < 16; r++) { ROW_FWD[96 + r] = -4.0 - (r + 0.5) * 0.50; ROW_DFWD[96 + r] = 0.50; }
  for (let c = 0; c < 8; c++)  { COL_LAT[c] = -12.0 + (c + 0.5) * 0.75; COL_DLAT[c] = 0.75; }
  for (let c = 0; c < 48; c++) { COL_LAT[8 + c] = -6.0 + (c + 0.5) * 0.25; COL_DLAT[8 + c] = 0.25; }
  for (let c = 0; c < 8; c++)  { COL_LAT[56 + c] = 6.0 + (c + 0.5) * 0.75; COL_DLAT[56 + c] = 0.75; }

  const FWD_CURVS = [-0.26, -0.17, -0.085, 0.0, 0.085, 0.17, 0.26];

  // Camera presets (Z-up right-handed: +X right, +Y forward, +Z up)
  const DEF_3D  = { yaw: 0.0,   pitch: 0.5934, dist: 21.5, tx: 0.0, ty: 8.0, tz: 0.55 };
  const DEF_ISO = { yaw: -0.62, pitch: 0.68,   dist: 23.5, tx: 0.0, ty: 8.0, tz: 0.55 };
  const DEF_2D  = { yaw: 0.0,   pitch: 1.568,  dist: 37.5, tx: 0.0, ty: 8.5, tz: 0.0  };
  const cam = Object.assign({}, DEF_3D);
  const camTarget = Object.assign({}, DEF_3D);
  let camPreset = 'follow'; // 'follow' | 'iso45' | 'top2d' | 'manual'
  let followMode = true;
  let followPitchEmaDeg = 0.0;
  let showOverhead = true;
  let showArcs = true;
  let showBrickSeams = true;
  let sharpV2EnabledState = true;
  let sharpV2Toggling = false;
  let paused = false;
  let hostVisible = true;

  // Live BEV state
  let latestGrid = new Uint8Array(BEV_CELLS);
  let latestParallax = null;
  let latestZMask = null;
  let latestDzM = DZ_M;
  let latestSnap = null;
  let latestS1State = '';
  let latestTarget = null;
  let latestPlannedPath = null;
  let latestBodyYawRad = 0.0;
  let latestHasCells = false;
  let pulsePhase = 0.0;
  let lastPulseMeshTs = 0;
  let meshDirty = true;
  let pollInFlight = false;
  let lastFetchOkTs = 0;
  let pollRateEma = 0;
  let lastPollTs = 0;

  function decodeB64(b64) {
    if (typeof b64 !== 'string' || b64.length < 4) return null;
    try {
      const bin = atob(b64);
      const n = bin.length;
      const out = new Uint8Array(n);
      for (let i = 0; i < n; i++) out[i] = bin.charCodeAt(i);
      return out;
    } catch (_) {
      return null;
    }
  }

  // Matrix math (column-major 4x4)
  function mat4Mul(a, b, out) {
    for (let col = 0; col < 4; col++) {
      const b0 = b[col * 4], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3];
      out[col * 4]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
      out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
      out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
  }

  const eyeOut = new Float32Array(3);
  const mvpOut = new Float32Array(16);
  function buildMVP(aspect) {
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const ex = cam.tx + cam.dist * cp * sy;
    const ey = cam.ty - cam.dist * cp * cy;
    const ez = cam.tz + cam.dist * sp;
    eyeOut[0] = ex; eyeOut[1] = ey; eyeOut[2] = ez;

    let fx = cam.tx - ex, fy = cam.ty - ey, fz = cam.tz - ez;
    const fl = Math.hypot(fx, fy, fz) || 1.0;
    fx /= fl; fy /= fl; fz /= fl;

    const ux = -sy * sp, uy = cy * sp, uz = cp;
    let rx = fy * uz - fz * uy, ry = fz * ux - fx * uz, rz = fx * uy - fy * ux;
    const rl = Math.hypot(rx, ry, rz) || 1.0;
    rx /= rl; ry /= rl; rz /= rl;
    const tux = ry * fz - rz * fy, tuy = rz * fx - rx * fz, tuz = rx * fy - ry * fx;

    const V = new Float32Array([
      rx, tux, -fx, 0,
      ry, tuy, -fy, 0,
      rz, tuz, -fz, 0,
      -(rx * ex + ry * ey + rz * ez),
      -(tux * ex + tuy * ey + tuz * ez),
      (fx * ex + fy * ey + fz * ez),
      1,
    ]);
    const fovY = 46.0 * Math.PI / 180.0;
    const f = 1.0 / Math.tan(fovY * 0.5);
    const near = 0.25, far = 220.0;
    const nf = 1.0 / (near - far);
    const P = new Float32Array([
      f / Math.max(0.2, aspect), 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
    return mat4Mul(P, V, mvpOut);
  }

  // ============================================================================
  // 3-Tier Renderer: WebGL2 Instanced Beveled Voxels -> WebGL1 -> Canvas2D 3D
  // Exact 1:1 port of V3MetalBEVVoxel3DRenderer.swift (`vox3d_box_vertex/fragment`)!
  // ============================================================================
  const canvas = document.getElementById('bevCanvas');
  const stage = document.getElementById('stage');
  let gl = null;
  let ctx2d = null;
  let renderTier = '2d'; // 'webgl2' | 'webgl1' | '2d'

  function updateEngineHud() {
    const el = document.getElementById('hudEngine');
    if (!el) return;
    if (renderTier === 'webgl2') {
      el.textContent = `WebGL2 Instanced Bevel 60fps | Box O:${opaqueBoxCount} T:${transBoxCount}`;
    } else if (renderTier === 'webgl1') {
      el.textContent = `WebGL1 VBO 60fps | Box O:${opaqueBoxCount} T:${transBoxCount}`;
    } else {
      el.textContent = `Canvas2D 3D Fallback | Box O:${opaqueBoxCount} T:${transBoxCount}`;
    }
  }

  function enableCanvas2DFallback(reason) {
    renderTier = '2d';
    gl = null;
    if (!ctx2d) ctx2d = canvas.getContext('2d');
    const el = document.getElementById('hudEngine');
    if (el) el.textContent = reason ? ('Canvas2D 3D (' + reason + ')') : 'Canvas2D 3D Fallback';
  }

  try {
    const gl2 = canvas.getContext('webgl2', { antialias: true, alpha: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    if (gl2) {
      gl = gl2;
      renderTier = 'webgl2';
    } else {
      const gl1 = canvas.getContext('webgl', { antialias: true, alpha: false, preserveDrawingBuffer: true })
        || canvas.getContext('experimental-webgl', { antialias: true, alpha: false, preserveDrawingBuffer: true });
      if (gl1) {
        gl = gl1;
        renderTier = 'webgl1';
      }
    }
  } catch (_) {
    gl = null;
  }
  if (!gl) enableCanvas2DFallback('no-webgl');

  // Unified zero-GC instance pools (16 floats / box):
  // [0..3]=center.xyz,bevel  [4..7]=halfExt.xyz,yawRad  [8..11]=color.rgba  [12..15]=edgeTint.rgba
  const INST_STRIDE = 16;
  const MAX_OPAQUE_BOXES = 10000;
  const MAX_TRANS_BOXES = 10000;
  const opaqueInst = new Float32Array(MAX_OPAQUE_BOXES * INST_STRIDE);
  const transInst = new Float32Array(MAX_TRANS_BOXES * INST_STRIDE);
  let opaqueBoxCount = 0, transBoxCount = 0;

  // Flat vertex pools for lines & custom non-box translucent triangles (FOV fan, Planned Path ribbon)
  // Stride = 7 floats [x, y, z, r, g, b, a]
  const VTX_STRIDE = 7;
  const MAX_LINE_VERTS = 12288;
  const MAX_TRI_TRANS_VERTS = 4096;
  const lineBuf = new Float32Array(MAX_LINE_VERTS * VTX_STRIDE);
  const triTransBuf = new Float32Array(MAX_TRI_TRANS_VERTS * VTX_STRIDE);
  let lineCount = 0, triTransCount = 0;

  // WebGL1/Canvas2D expanded box buffers (allocated lazily ONLY when renderTier !== 'webgl2')
  let gl1OpaqueBuf = null, gl1TransBuf = null;
  let gl1OpaqueCount = 0, gl1TransCount = 0;
  const MAX_GL1_VERTS = 180000;

  // 36-vertex unit cube [-1,+1]^3 with (pos3, normal3, uv2) -> 8 floats/vert
  function buildUnitCubeVerts() {
    const out = [];
    const face = (p0, p1, p2, p3, n) => {
      out.push(
        p0[0], p0[1], p0[2], n[0], n[1], n[2], 0, 0,
        p1[0], p1[1], p1[2], n[0], n[1], n[2], 1, 0,
        p2[0], p2[1], p2[2], n[0], n[1], n[2], 1, 1,
        p0[0], p0[1], p0[2], n[0], n[1], n[2], 0, 0,
        p2[0], p2[1], p2[2], n[0], n[1], n[2], 1, 1,
        p3[0], p3[1], p3[2], n[0], n[1], n[2], 0, 1
      );
    };
    // +Z top
    face([-1,-1, 1], [ 1,-1, 1], [ 1, 1, 1], [-1, 1, 1], [ 0, 0, 1]);
    // -Z bottom
    face([-1, 1,-1], [ 1, 1,-1], [ 1,-1,-1], [-1,-1,-1], [ 0, 0,-1]);
    // -Y south (facing camera)
    face([-1,-1,-1], [ 1,-1,-1], [ 1,-1, 1], [-1,-1, 1], [ 0,-1, 0]);
    // +Y north (away)
    face([ 1, 1,-1], [-1, 1,-1], [-1, 1, 1], [ 1, 1, 1], [ 0, 1, 0]);
    // +X east (right)
    face([ 1,-1,-1], [ 1, 1,-1], [ 1, 1, 1], [ 1,-1, 1], [ 1, 0, 0]);
    // -X west (left)
    face([-1, 1,-1], [-1,-1,-1], [-1,-1, 1], [-1, 1, 1], [-1, 0, 0]);
    return new Float32Array(out);
  }

  // GPU handles
  let boxProg = null, lineProg = null;
  let uBoxMvp = null, uBoxCamPos = null, uBoxFogCol = null, uBoxBrick = null, uBoxDz = null;
  let uLineMvp = null, uLineCamPos = null, uLineFogCol = null;
  let aLinePos = -1, aLineCol = -1;
  let glCubeVbo = null, glOpaqueInstVbo = null, glTransInstVbo = null;
  let vaoOpaque = null, vaoTrans = null;
  let glLineVbo = null, glTriTransVbo = null;
  let gl1OpaqueVbo = null, gl1TransVbo = null;

  function compileShader(type, src) {
    const sh = gl.createShader(type);
    if (!sh) return null;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  }

  function linkProgram(vsSrc, fsSrc) {
    const vs = compileShader(gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl.FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) return null;
    const p = gl.createProgram();
    if (!p) return null;
    gl.attachShader(p, vs);
    gl.attachShader(p, fs);
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      gl.deleteProgram(p);
      return null;
    }
    return p;
  }

  if (gl) {
    try {
      // Line & flat-triangle program (works on both WebGL2 and WebGL1)
      const lineVs = `
        attribute vec3 aPos;
        attribute vec4 aCol;
        uniform mat4 uMvp;
        varying vec4 vCol;
        varying vec3 vWorldPos;
        void main() {
          gl_Position = uMvp * vec4(aPos, 1.0);
          vCol = aCol;
          vWorldPos = aPos;
        }`;
      const lineFs = `
        precision mediump float;
        uniform vec3 uCamPos;
        uniform vec3 uFogCol;
        varying vec4 vCol;
        varying vec3 vWorldPos;
        void main() {
          float dist = length(vWorldPos - uCamPos);
          float fogT = clamp((dist - 26.0) / 30.0, 0.0, 0.38);
          vec3 col = mix(vCol.rgb, uFogCol, fogT);
          gl_FragColor = vec4(col, vCol.a);
        }`;
      lineProg = linkProgram(lineVs, lineFs);
      if (!lineProg) {
        enableCanvas2DFallback('line-shader-err');
      } else {
        aLinePos = gl.getAttribLocation(lineProg, 'aPos');
        aLineCol = gl.getAttribLocation(lineProg, 'aCol');
        uLineMvp = gl.getUniformLocation(lineProg, 'uMvp');
        uLineCamPos = gl.getUniformLocation(lineProg, 'uCamPos');
        uLineFogCol = gl.getUniformLocation(lineProg, 'uFogCol');

        glLineVbo = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, glLineVbo);
        gl.bufferData(gl.ARRAY_BUFFER, lineBuf.byteLength, gl.DYNAMIC_DRAW);

        glTriTransVbo = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, glTriTransVbo);
        gl.bufferData(gl.ARRAY_BUFFER, triTransBuf.byteLength, gl.DYNAMIC_DRAW);
      }

      if (gl && renderTier === 'webgl2') {
        // Exact 1:1 port of Native Metal `vox3d_box_vertex` / `vox3d_box_fragment` (Z-up world space!)
        const boxVs = `#version 300 es
          precision highp float;
          layout(location = 0) in vec3 aPos;
          layout(location = 1) in vec3 aNormal;
          layout(location = 2) in vec2 aUv;
          layout(location = 3) in vec4 aCenterBevel;
          layout(location = 4) in vec4 aHalfExtYaw;
          layout(location = 5) in vec4 aColor;
          layout(location = 6) in vec4 aEdgeTint;
          uniform mat4 uMvp;
          out vec4 vColor;
          out vec4 vEdgeTint;
          out vec3 vWorldPos;
          out vec3 vNormal;
          out vec2 vUv;
          out float vBevel;
          out float vHalfZ;
          void main() {
            vec3 lp = aPos * aHalfExtYaw.xyz;
            vec3 ln = aNormal;
            float yaw = aHalfExtYaw.w;
            if (abs(yaw) > 0.0001) {
              float cy = cos(yaw);
              float sy = sin(yaw);
              lp = vec3(lp.x * cy + lp.y * sy, -lp.x * sy + lp.y * cy, lp.z);
              ln = vec3(ln.x * cy + ln.y * sy, -ln.x * sy + ln.y * cy, ln.z);
            }
            vec3 wp = aCenterBevel.xyz + lp;
            gl_Position = uMvp * vec4(wp, 1.0);
            vColor = aColor;
            vEdgeTint = aEdgeTint;
            vWorldPos = wp;
            vNormal = ln;
            vUv = aUv;
            vBevel = aCenterBevel.w;
            vHalfZ = aHalfExtYaw.z;
          }`;
        const boxFs = `#version 300 es
          precision highp float;
          uniform vec3 uCamPos;
          uniform vec3 uFogCol;
          uniform float uBrickSeam;
          uniform float uDzM;
          in vec4 vColor;
          in vec4 vEdgeTint;
          in vec3 vWorldPos;
          in vec3 vNormal;
          in vec2 vUv;
          in float vBevel;
          in float vHalfZ;
          out vec4 fragColor;
          void main() {
            vec3 n = normalize(vNormal);
            // Studio directional key (0.42, 0.84up, -0.34fwd) + cool rim (-0.55, 0.35up, 0.76fwd) in Z-up!
            vec3 keyDir = normalize(vec3(0.42, -0.34, 0.84));
            vec3 rimDir = normalize(vec3(-0.55, 0.76, 0.35));
            float ndl = max(0.0, dot(n, keyDir));
            float rim = max(0.0, dot(n, rimDir));
            float topBoost = (n.z > 0.5) ? 1.12 : ((n.z < -0.5) ? 0.55 : 0.90);
            float shade = (0.42 + 0.52 * ndl + 0.16 * rim) * topBoost;

            vec3 baseCol = vColor.rgb * shade;

            // Vertical height luminosity lift so tall 3D walls pop against ground
            float hLift = clamp(vWorldPos.z * 0.08, 0.0, 0.22);
            baseCol += vEdgeTint.rgb * hLift * 0.35;

            // Crisp procedural voxel bevel/edge highlight matching Native Metal smoothstep(0.035, 0.115)
            vec2 dEdge = min(vUv, 1.0 - vUv);
            float minEdge = min(dEdge.x, dEdge.y);
            float edgeMask = (1.0 - smoothstep(0.035, 0.115, minEdge)) * vBevel;
            baseCol = mix(baseCol, vEdgeTint.rgb, clamp(edgeMask * vEdgeTint.a, 0.0, 0.85));

            // Optional 0.35m horizontal Z-layer brick seams on tall 3D obstacles
            if (uBrickSeam > 0.5 && abs(n.z) < 0.5 && vHalfZ >= 0.22 && vBevel > 0.5) {
              float layerF = fract(vWorldPos.z / max(0.08, uDzM));
              float seamDist = min(layerF, 1.0 - layerF);
              float seamMask = 1.0 - smoothstep(0.035, 0.105, seamDist);
              vec3 mortarCol = baseCol * 0.68;
              vec3 lipCol = mix(baseCol, vEdgeTint.rgb, 0.38);
              vec3 seamCol = mix(mortarCol, lipCol, step(0.5, layerF) * 0.55);
              baseCol = mix(baseCol, seamCol, seamMask * 0.62);
            }

            // Gentle horizon atmospheric fog past 26m (preserves crisp 32m horizon visibility!)
            float dist = length(vWorldPos - uCamPos);
            float fogT = clamp((dist - 26.0) / 28.0, 0.0, 0.40);
            vec3 finalCol = mix(baseCol, uFogCol, fogT);
            fragColor = vec4(finalCol, vColor.a);
          }`;
        boxProg = linkProgram(boxVs, boxFs);
        if (boxProg) {
          uBoxMvp = gl.getUniformLocation(boxProg, 'uMvp');
          uBoxCamPos = gl.getUniformLocation(boxProg, 'uCamPos');
          uBoxFogCol = gl.getUniformLocation(boxProg, 'uFogCol');
          uBoxBrick = gl.getUniformLocation(boxProg, 'uBrickSeam');
          uBoxDz = gl.getUniformLocation(boxProg, 'uDzM');

          const cubeVerts = buildUnitCubeVerts();
          glCubeVbo = gl.createBuffer();
          gl.bindBuffer(gl.ARRAY_BUFFER, glCubeVbo);
          gl.bufferData(gl.ARRAY_BUFFER, cubeVerts, gl.STATIC_DRAW);

          glOpaqueInstVbo = gl.createBuffer();
          gl.bindBuffer(gl.ARRAY_BUFFER, glOpaqueInstVbo);
          gl.bufferData(gl.ARRAY_BUFFER, opaqueInst.byteLength, gl.DYNAMIC_DRAW);

          glTransInstVbo = gl.createBuffer();
          gl.bindBuffer(gl.ARRAY_BUFFER, glTransInstVbo);
          gl.bufferData(gl.ARRAY_BUFFER, transInst.byteLength, gl.DYNAMIC_DRAW);

          const setupBoxVao = (instVbo) => {
            const vao = gl.createVertexArray();
            gl.bindVertexArray(vao);
            gl.bindBuffer(gl.ARRAY_BUFFER, glCubeVbo);
            gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
            gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
            gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
            gl.bindBuffer(gl.ARRAY_BUFFER, instVbo);
            gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 64, 0);  gl.vertexAttribDivisor(3, 1);
            gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 4, gl.FLOAT, false, 64, 16); gl.vertexAttribDivisor(4, 1);
            gl.enableVertexAttribArray(5); gl.vertexAttribPointer(5, 4, gl.FLOAT, false, 64, 32); gl.vertexAttribDivisor(5, 1);
            gl.enableVertexAttribArray(6); gl.vertexAttribPointer(6, 4, gl.FLOAT, false, 64, 48); gl.vertexAttribDivisor(6, 1);
            gl.bindVertexArray(null);
            return vao;
          };
          vaoOpaque = setupBoxVao(glOpaqueInstVbo);
          vaoTrans = setupBoxVao(glTransInstVbo);
        } else {
          // Graceful downgrade to WebGL1 non-instanced VBO path
          renderTier = 'webgl1';
        }
      }

      if (gl && renderTier === 'webgl1') {
        gl1OpaqueBuf = new Float32Array(MAX_GL1_VERTS * VTX_STRIDE);
        gl1TransBuf = new Float32Array(MAX_GL1_VERTS * VTX_STRIDE);
        gl1OpaqueVbo = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, gl1OpaqueVbo);
        gl.bufferData(gl.ARRAY_BUFFER, gl1OpaqueBuf.byteLength, gl.DYNAMIC_DRAW);
        gl1TransVbo = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, gl1TransVbo);
        gl.bufferData(gl.ARRAY_BUFFER, gl1TransBuf.byteLength, gl.DYNAMIC_DRAW);
      }

      if (gl) {
        canvas.addEventListener('webglcontextlost', (ev) => {
          ev.preventDefault();
          enableCanvas2DFallback('ctx-lost');
        }, false);
      }
    } catch (_) {
      enableCanvas2DFallback('init-err');
    }
  }

  // Unified scene geometry emitters
  function pushOpaqueBox(cx, cy, cz, hx, hy, hz, r, g, b, a, er, eg, eb, ea, bevel, yaw) {
    if (opaqueBoxCount >= MAX_OPAQUE_BOXES) return;
    const o = opaqueBoxCount * INST_STRIDE;
    opaqueInst[o]    = cx;  opaqueInst[o+1]  = cy;  opaqueInst[o+2]  = cz;  opaqueInst[o+3]  = bevel;
    opaqueInst[o+4]  = hx;  opaqueInst[o+5]  = hy;  opaqueInst[o+6]  = hz;  opaqueInst[o+7]  = yaw || 0.0;
    opaqueInst[o+8]  = r;   opaqueInst[o+9]  = g;   opaqueInst[o+10] = b;   opaqueInst[o+11] = a;
    opaqueInst[o+12] = er;  opaqueInst[o+13] = eg;  opaqueInst[o+14] = eb;  opaqueInst[o+15] = ea;
    opaqueBoxCount++;
  }

  function pushTransBox(cx, cy, cz, hx, hy, hz, r, g, b, a, er, eg, eb, ea, bevel, yaw) {
    if (transBoxCount >= MAX_TRANS_BOXES) return;
    const o = transBoxCount * INST_STRIDE;
    transInst[o]    = cx;  transInst[o+1]  = cy;  transInst[o+2]  = cz;  transInst[o+3]  = bevel;
    transInst[o+4]  = hx;  transInst[o+5]  = hy;  transInst[o+6]  = hz;  transInst[o+7]  = yaw || 0.0;
    transInst[o+8]  = r;   transInst[o+9]  = g;   transInst[o+10] = b;   transInst[o+11] = a;
    transInst[o+12] = er;  transInst[o+13] = eg;  transInst[o+14] = eb;  transInst[o+15] = ea;
    transBoxCount++;
  }

  function pushTri(buf, cnt, maxC, x0,y0,z0, x1,y1,z1, x2,y2,z2, r,g,b,a) {
    if (cnt + 3 > maxC) return cnt;
    let o = cnt * VTX_STRIDE;
    buf[o]=x0; buf[o+1]=y0; buf[o+2]=z0; buf[o+3]=r; buf[o+4]=g; buf[o+5]=b; buf[o+6]=a; o+=7;
    buf[o]=x1; buf[o+1]=y1; buf[o+2]=z1; buf[o+3]=r; buf[o+4]=g; buf[o+5]=b; buf[o+6]=a; o+=7;
    buf[o]=x2; buf[o+1]=y2; buf[o+2]=z2; buf[o+3]=r; buf[o+4]=g; buf[o+5]=b; buf[o+6]=a;
    return cnt + 3;
  }

  function pushQuad(buf, cnt, maxC, x0,y0,z0, x1,y1,z1, x2,y2,z2, x3,y3,z3, r,g,b,a) {
    cnt = pushTri(buf, cnt, maxC, x0,y0,z0, x1,y1,z1, x2,y2,z2, r,g,b,a);
    return pushTri(buf, cnt, maxC, x0,y0,z0, x2,y2,z2, x3,y3,z3, r,g,b,a);
  }

  function pushLine(x0,y0,z0, x1,y1,z1, r,g,b,a) {
    if (lineCount + 2 > MAX_LINE_VERTS) return;
    let o = lineCount * VTX_STRIDE;
    lineBuf[o]=x0; lineBuf[o+1]=y0; lineBuf[o+2]=z0; lineBuf[o+3]=r; lineBuf[o+4]=g; lineBuf[o+5]=b; lineBuf[o+6]=a; o+=7;
    lineBuf[o]=x1; lineBuf[o+1]=y1; lineBuf[o+2]=z1; lineBuf[o+3]=r; lineBuf[o+4]=g; lineBuf[o+5]=b; lineBuf[o+6]=a;
    lineCount += 2;
  }

  function pushWireBox(x0, y0, z0, x1, y1, z1, r, g, b, a) {
    pushLine(x0,y0,z0, x1,y0,z0, r,g,b,a); pushLine(x1,y0,z0, x1,y1,z0, r,g,b,a);
    pushLine(x1,y1,z0, x0,y1,z0, r,g,b,a); pushLine(x0,y1,z0, x0,y0,z0, r,g,b,a);
    pushLine(x0,y0,z1, x1,y0,z1, r,g,b,a); pushLine(x1,y0,z1, x1,y1,z1, r,g,b,a);
    pushLine(x1,y1,z1, x0,y1,z1, r,g,b,a); pushLine(x0,y1,z1, x0,y0,z1, r,g,b,a);
    pushLine(x0,y0,z0, x0,y0,z1, r,g,b,a); pushLine(x1,y0,z0, x1,y0,z1, r,g,b,a);
    pushLine(x1,y1,z0, x1,y1,z1, r,g,b,a); pushLine(x0,y1,z0, x0,y1,z1, r,g,b,a);
  }

  function pushCircleXY(cx, cy, rad, z, segs, r, g, b, a) {
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2.0;
      const a1 = ((i + 1) / segs) * Math.PI * 2.0;
      pushLine(
        cx + Math.cos(a0) * rad, cy + Math.sin(a0) * rad, z,
        cx + Math.cos(a1) * rad, cy + Math.sin(a1) * rad, z,
        r, g, b, a
      );
    }
  }

  function targetKindPalette(kind) {
    const k = String(kind || '').toLowerCase();
    if (k === 'car' || k === 'vehicle') return [1.0, 0.80, 0.14];
    if (k === 'paynspray' || k === 'garage' || k === 'sell') return [0.95, 0.36, 0.90];
    return [0.16, 0.90, 0.99];
  }

  // Expand instanced boxes into flat shaded triangles ONLY for WebGL1 / Canvas2D fallback
  function expandInstancesToTris(instBuf, boxCnt, outBuf, maxVerts) {
    let cnt = 0;
    for (let i = 0; i < boxCnt; i++) {
      const o = i * INST_STRIDE;
      const cx = instBuf[o], cy = instBuf[o+1], cz = instBuf[o+2];
      const hx = instBuf[o+4], hy = instBuf[o+5], hz = instBuf[o+6], yaw = instBuf[o+7];
      const r = instBuf[o+8], g = instBuf[o+9], b = instBuf[o+10], a = instBuf[o+11];
      const z0 = cz - hz, z1 = cz + hz;
      const topOnly = (hz <= 0.025);
      let x00, y00, x10, y10, x11, y11, x01, y01;
      if (Math.abs(yaw) > 0.0001) {
        const cY = Math.cos(yaw), sY = Math.sin(yaw);
        const rx = (lx, ly) => cx + lx * cY + ly * sY;
        const ry = (lx, ly) => cy - lx * sY + ly * cY;
        x00 = rx(-hx, -hy); y00 = ry(-hx, -hy);
        x10 = rx( hx, -hy); y10 = ry( hx, -hy);
        x11 = rx( hx,  hy); y11 = ry( hx,  hy);
        x01 = rx(-hx,  hy); y01 = ry(-hx,  hy);
      } else {
        x00 = cx - hx; y00 = cy - hy;
        x10 = cx + hx; y10 = cy - hy;
        x11 = cx + hx; y11 = cy + hy;
        x01 = cx - hx; y01 = cy + hy;
      }
      // Top (+Z, 1.05x)
      const tr = Math.min(1, r * 1.06), tg = Math.min(1, g * 1.06), tb = Math.min(1, b * 1.06);
      cnt = pushQuad(outBuf, cnt, maxVerts, x00,y00,z1, x10,y10,z1, x11,y11,z1, x01,y01,z1, tr, tg, tb, a);
      if (topOnly) continue;
      cnt = pushQuad(outBuf, cnt, maxVerts, x00,y00,z0, x10,y10,z0, x10,y10,z1, x00,y00,z1, r*0.64, g*0.64, b*0.64, a);
      cnt = pushQuad(outBuf, cnt, maxVerts, x11,y11,z0, x01,y01,z0, x01,y01,z1, x11,y11,z1, r*0.80, g*0.80, b*0.80, a);
      cnt = pushQuad(outBuf, cnt, maxVerts, x01,y01,z0, x00,y00,z0, x00,y00,z1, x01,y01,z1, r*0.58, g*0.58, b*0.58, a);
      cnt = pushQuad(outBuf, cnt, maxVerts, x10,y10,z0, x11,y11,z0, x11,y11,z1, x10,y10,z1, r*0.76, g*0.76, b*0.76, a);
      if (cnt + 30 > maxVerts) break;
    }
    return cnt;
  }

  function rebuildMesh() {
    opaqueBoxCount = 0;
    transBoxCount = 0;
    lineCount = 0;
    triTransCount = 0;

    const pulse = 0.58 + 0.42 * Math.sin(pulsePhase * Math.PI * 2.0 * 1.1);
    const dz = latestDzM || DZ_M;

    // 1) Wide-Range 360° Dark Base Floor Slab + Far-Rear / Mid-Far / Ultra-Far Ground Accents (1:1 Swift :528-558)
    pushOpaqueBox(0.0, 10.0, -0.028, 12.0, 22.0, 0.020, 0.032, 0.046, 0.078, 1.0, 0.08, 0.14, 0.22, 0.35, 0.15, 0.0);
    pushOpaqueBox(0.0, -8.0, -0.020, 11.96, 3.98, 0.015, 0.040, 0.056, 0.098, 1.0, 0.18, 0.30, 0.48, 0.38, 0.20, 0.0);
    pushOpaqueBox(0.0, 12.0, -0.020, 11.96, 3.98, 0.015, 0.042, 0.064, 0.108, 1.0, 0.16, 0.34, 0.50, 0.40, 0.20, 0.0);
    pushOpaqueBox(0.0, 24.0, -0.022, 11.96, 7.98, 0.014, 0.036, 0.056, 0.098, 1.0, 0.14, 0.28, 0.46, 0.36, 0.18, 0.0);

    // 2) Perspective Wide-Range 360° Grid + Dashed Luminous Cyan Dual-Res Seams (±6m, -4m, +8m) + Range Lines (1:1 Swift :561-604)
    for (let xi = -12; xi <= 12; xi += 2) {
      if (xi === -6 || xi === 6) {
        for (let yd = -12.0; yd < 31.95; yd += 1.45) {
          pushLine(xi, yd, 0.026, xi, Math.min(32.0, yd + 0.85), 0.026, 0.24, 0.78, 0.96, 0.56);
        }
      } else {
        const isC = (xi === 0);
        const nr = isC ? 0.22 : 0.14, ng = isC ? 0.48 : 0.26, nb = isC ? 0.64 : 0.38, na = isC ? 0.52 : 0.40;
        const fr = isC ? 0.26 : 0.16, fg = isC ? 0.56 : 0.32, fb = isC ? 0.74 : 0.48, fa = isC ? 0.50 : 0.34;
        pushLine(xi, -12.0, 0.015, xi, -4.0, 0.015, fr, fg, fb, fa);
        pushLine(xi,  -4.0, 0.015, xi,  8.0, 0.015, nr, ng, nb, na);
        pushLine(xi,   8.0, 0.015, xi, 32.0, 0.015, fr, fg, fb, fa);
      }
    }
    for (let yi = -12; yi <= 32; yi += 4) {
      if (yi === 8 || yi === -4) {
        const aS = yi === 8 ? 0.85 : 0.72;
        for (let xd = -12.0; xd < 11.95; xd += 1.15) {
          pushLine(xd, yi, 0.032, Math.min(12.0, xd + 0.70), yi, 0.032, 0.28, 0.86, 1.00, aS);
        }
      } else if (yi === -12 || yi === -8) {
        pushLine(-12.0, yi, 0.026, 12.0, yi, 0.026, 0.34, 0.68, 0.94, yi === -12 ? 0.68 : 0.48);
      } else if (yi === 16 || yi === 24) {
        pushLine(-12.0, yi, 0.026, 12.0, yi, 0.026, 0.32, 0.72, 0.96, yi === 16 ? 0.62 : 0.48);
      } else if (yi === 32) {
        pushLine(-12.0, yi, 0.030, 12.0, yi, 0.030, 0.42, 0.80, 1.00, 0.76);
      } else if (yi === 0) {
        pushLine(-12.0, yi, 0.020, 12.0, yi, 0.020, 0.26, 0.54, 0.68, 0.48);
      } else {
        const isFarL = (yi > 8 || yi < -4);
        pushLine(-12.0, yi, 0.015, 12.0, yi, 0.015, isFarL ? 0.16 : 0.14, isFarL ? 0.32 : 0.26, isFarL ? 0.48 : 0.38, isFarL ? 0.34 : 0.40);
      }
    }

    // 3) True 3D Voxels from `112×64` + 8-Bit `voxelZMask112x64Base64` + `parallaxMaskBase64` (1:1 Swift :611-815)
    const g = latestGrid;
    const parArr = latestParallax;
    const zmArr = latestZMask;
    const hasPar = Boolean(parArr && parArr.length === BEV_CELLS);
    const hasZm = Boolean(zmArr && zmArr.length === BEV_CELLS);

    if (g && g.length === BEV_CELLS) {
      for (let r = 0; r < BEV_H; r++) {
        const isFar = (r < 48) || (r >= 96);
        const fwdM = ROW_FWD[r];
        const hy = ROW_DFWD[r] * 0.5 * 0.912;
        const rowBase = r * BEV_W;
        let roadRunStart = -1, roadRunSumV = 0.0, roadRunCount = 0;

        const flushRoadRun = (endExcl) => {
          if (roadRunStart < 0 || roadRunCount <= 0) return;
          const c0 = roadRunStart, c1 = endExcl - 1;
          const lat0 = COL_LAT[c0] - COL_DLAT[c0] * 0.5;
          const lat1 = COL_LAT[c1] + COL_DLAT[c1] * 0.5;
          const cx = 0.5 * (lat0 + lat1);
          const spanHX = Math.max(0.115, 0.5 * (lat1 - lat0) - 0.008);
          const meanV = roadRunSumV / roadRunCount;
          const t = Math.max(0.0, Math.min(1.0, (meanV - 1.0) / 48.0));
          const gVal = isFar ? (0.15 + 0.13 * t) : (0.22 + 0.20 * t);
          pushOpaqueBox(cx, fwdM, 0.016, spanHX, hy * 1.03, 0.016, 0.045, gVal, 0.16 + 0.09 * t, 1.0, 0.12, 0.44, 0.30, 0.26, 0.20, 0.0);
          roadRunStart = -1; roadRunSumV = 0.0; roadRunCount = 0;
        };

        for (let c = 0; c < BEV_W; c++) {
          const idx = rowBase + c;
          const v = g[idx];
          const zm = hasZm ? zmArr[idx] : 0;
          const pm = hasPar ? parArr[idx] : 0;
          const isParallaxHit = (pm >= 90) && (v < 245);
          const isPaintStripe = (v === 49) && !isParallaxHit;
          const isWalkedFlat = (v === 48) && !isParallaxHit;
          const isPureRoad = (v >= 1 && v <= 47) && !isParallaxHit;
          if (!isPureRoad) flushRoadRun(c);
          if (v === 0 && zm === 0 && !isParallaxHit) continue;

          const latM = COL_LAT[c];
          const hx = COL_DLAT[c] * 0.5 * 0.912;
          const hasOverheadBit = (zm & 0xC0) !== 0;

          if (isPureRoad) {
            if (roadRunStart < 0) roadRunStart = c;
            roadRunSumV += v;
            roadRunCount++;
          } else if (isWalkedFlat) {
            pushOpaqueBox(latM, fwdM, 0.020, hx * 1.03, hy * 1.03, 0.018, 0.10, 0.56, 0.48, 1.0, 0.24, 0.86, 0.72, 0.62, 0.22, 0.0);
          } else if (isPaintStripe) {
            pushOpaqueBox(latM, fwdM, 0.022, hx * 1.02, hy * 1.03, 0.018, 0.94, 0.97, 1.00, 1.0, 1.00, 1.00, 1.00, 0.88, 0.25, 0.0);
          } else if (v >= 245) {
            // L5 Contact Lock — vivid pulsing magenta block!
            const h = 0.78 + 0.22 * pulse;
            pushOpaqueBox(latM, fwdM, h * 0.5, hx, hy, h * 0.5, 0.96, 0.14 + 0.12 * pulse, 0.80, 1.0, 1.00, 0.62, 0.96, 0.95, 1.0, 0.0);
          } else if (isParallaxHit) {
            // Visual Parallax-Discovered 3D Column (electric cyan-magenta)
            const tp = pm / 255.0;
            let hiBin = 0;
            const colBits = zm & 0x3E;
            if (colBits !== 0) {
              for (let b = 5; b >= 1; b--) { if ((colBits & (1 << b)) !== 0) { hiBin = b; break; } }
            }
            const h = hiBin > 0 ? (hiBin + 1) * dz : (1.10 + 0.55 * tp);
            pushOpaqueBox(latM, fwdM, h * 0.5, hx, hy, h * 0.5, 0.18 + 0.68 * tp, 0.92 - 0.50 * tp, 1.00, 1.0, 1.00, 0.34, 0.94, 0.98, 1.0, 0.0);
          } else if (v >= 230) {
            // Pure Overhead cell (`>= 2.10m` floating translucent sky-blue slab)
            if (showOverhead) {
              const botH = ((zm & 0x40) !== 0 || zm === 0) ? 2.10 : 2.45;
              const topH = ((zm & 0x80) !== 0) ? 2.80 : 2.52;
              const halfH = Math.max(0.16, (topH - botH) * 0.5);
              pushTransBox(latM, fwdM, botH + halfH, hx * 1.02, hy * 1.02, halfH, 0.22, 0.84, 1.00, 0.44, 0.68, 0.96, 1.00, 0.92, 1.0, 0.0);
            }
          } else if (v >= 220) {
            // Low-Curb / Planter (`bin 0`, crisp teal slab)
            const h = 0.34;
            pushOpaqueBox(latM, fwdM, h * 0.5, hx, hy, h * 0.5, 0.12, 0.80, 0.74, 1.0, 0.50, 1.00, 0.94, 0.88, 0.90, 0.0);
          } else if (v >= 200) {
            // Minimap Building Contour Prior (architectural indigo prism)
            const t = (v - 200) / 19.0;
            const h = 0.80 + 0.45 * t;
            pushOpaqueBox(latM, fwdM, h * 0.5, hx, hy, h * 0.5, 0.32, 0.34, 0.74, 1.0, 0.62, 0.66, 1.00, 0.72, 0.75, 0.0);
          } else if (v >= 150) {
            // Water Hazard (sapphire-blue slab)
            const t = (v - 150) / 49.0;
            const h = 0.10 + 0.06 * t;
            pushOpaqueBox(latM, fwdM, h * 0.5, hx * 1.03, hy * 1.03, h * 0.5, 0.10, 0.46 + 0.20 * t, 0.96, 1.0, 0.42, 0.82, 1.00, 0.82, 0.65, 0.0);
          } else if (v >= 100) {
            // Dynamic Vehicle / Pedestrian (golden-amber scaled by real Z bins `1..4`)
            const t = (v - 100) / 49.0;
            let hiBin = 0;
            const dynBits = zm & 0x1E;
            if (dynBits !== 0) {
              for (let b = 4; b >= 1; b--) { if ((dynBits & (1 << b)) !== 0) { hiBin = b; break; } }
            }
            const h = hiBin > 0 ? (hiBin + 1) * dz : (1.15 + 0.55 * t);
            const baseR = isFar ? 0.92 : 1.00;
            const baseG = isFar ? (0.54 + 0.14 * t) : (0.60 + 0.18 * t);
            pushOpaqueBox(latM, fwdM, h * 0.5, hx, hy, h * 0.5, baseR, baseG, 0.10, 1.0, 1.00, 0.90, 0.48, 0.92, 0.95, 0.0);
          } else if (v >= 50) {
            // Static Wall / Pillar / Barrier (crimson column scaled by exact Z bins `1..5` -> `0.70..2.10m`)
            const t = (v - 50) / 49.0;
            let hiBin = 0;
            const wallBits = zm & 0x3E;
            if (wallBits !== 0) {
              for (let b = 5; b >= 1; b--) { if ((wallBits & (1 << b)) !== 0) { hiBin = b; break; } }
            }
            const h = hiBin > 0 ? (hiBin + 1) * dz : (0.75 + 1.35 * t);
            const cR = isFar ? (0.76 + 0.16 * t) : (0.86 + 0.14 * t);
            const cG = isFar ? 0.16 : 0.18;
            const cB = isFar ? 0.28 : 0.26;
            pushOpaqueBox(latM, fwdM, h * 0.5, hx, hy, h * 0.5, cR, cG, cB, 1.0, 1.00, 0.52, 0.58, 0.88, 0.92, 0.0);
          }

          // Simultaneous Floating Translucent Sky-Blue Overhead Slab (`bins 6..7`, `>2.10m`) ABOVE road/curb/wall!
          if (showOverhead && hasOverheadBit && v < 230) {
            const botH = (zm & 0x40) !== 0 ? 2.10 : 2.45;
            const topH = (zm & 0x80) !== 0 ? 2.80 : 2.52;
            const halfH = Math.max(0.16, (topH - botH) * 0.5);
            pushTransBox(latM, fwdM, botH + halfH, hx * 1.02, hy * 1.02, halfH, 0.22, 0.84, 1.00, 0.42, 0.68, 0.96, 1.00, 0.90, 1.0, 0.0);
          }
        }
        flushRoadRun(BEV_W);
      }
    }

    // 4) Ego Representation (On-Foot Capsule vs In-Vehicle Rotating Chassis) + Fixed Cyan R-Camera FOV Cone
    const s = latestSnap;
    const isOnFoot = Boolean((s && s.isOnFoot) || latestS1State === 'on_foot' || latestS1State === 'in_combat');
    const egoHalfL = isOnFoot ? 0.50 : 2.25;

    const fovOriginY = isOnFoot ? -1.45 : -2.65;
    const fovRange = 13.5;
    const fovHalfTan = Math.tan(34.0 * Math.PI / 180.0);
    const fovEndY = fovOriginY + fovRange;
    const fovHalfX = fovRange * fovHalfTan;
    triTransCount = pushTri(triTransBuf, triTransCount, MAX_TRI_TRANS_VERTS, 0.0, fovOriginY, 0.04, -fovHalfX, fovEndY, 0.04, 0.0, fovEndY, 0.04, 0.16, 0.78, 0.96, 0.075);
    triTransCount = pushTri(triTransBuf, triTransCount, MAX_TRI_TRANS_VERTS, 0.0, fovOriginY, 0.04, 0.0, fovEndY, 0.04, fovHalfX, fovEndY, 0.04, 0.16, 0.78, 0.96, 0.075);
    pushLine(0.0, fovOriginY, 0.09, -fovHalfX, fovEndY, 0.09, 0.25, 0.86, 1.0, 0.58);
    pushLine(0.0, fovOriginY, 0.09,  fovHalfX, fovEndY, 0.09, 0.25, 0.86, 1.0, 0.58);
    for (const arcR of [7.5, fovRange]) {
      const segs = 12;
      for (let k = 0; k < segs; k++) {
        const th0 = -0.5934 + (k / segs) * 1.1868;
        const th1 = -0.5934 + ((k + 1) / segs) * 1.1868;
        pushLine(Math.sin(th0) * arcR, fovOriginY + Math.cos(th0) * arcR, 0.08, Math.sin(th1) * arcR, fovOriginY + Math.cos(th1) * arcR, 0.08, 0.24, 0.82, 0.98, arcR < 10 ? 0.34 : 0.24);
      }
    }

    if (isOnFoot) {
      const bYaw = Number.isFinite(latestBodyYawRad) ? latestBodyYawRad : 0.0;
      const bxDir = Math.sin(bYaw), byDir = Math.cos(bYaw);
      const rxDir = Math.cos(bYaw), ryDir = -Math.sin(bYaw);
      pushTransBox(0.0, 0.0, 0.74, 0.30, 0.24, 0.58, 0.18, 0.88, 0.58, 0.44, 0.38, 1.00, 0.72, 0.90, 0.85, bYaw);
      pushTransBox(0.0, 0.0, 1.54, 0.17, 0.17, 0.18, 0.62, 1.00, 0.82, 0.52, 0.80, 1.00, 0.92, 0.90, 0.85, bYaw);
      const vx = bxDir * 0.17, vy = byDir * 0.17;
      pushOpaqueBox(vx, vy, 1.54, 0.10, 0.10, 0.08, 1.00, 0.88, 0.18, 1.0, 1.00, 0.96, 0.65, 0.95, 0.90, bYaw);
      pushLine(-rxDir * 0.38, -ryDir * 0.38, 1.08, rxDir * 0.38, ryDir * 0.38, 1.08, 1.0, 0.96, 0.55, 0.96);
      pushWireBox(-0.30, -0.24, 0.16, 0.30, 0.24, 1.32, 0.32, 0.98, 0.66, 0.92);
      pushWireBox(-0.17, -0.17, 1.36, 0.17, 0.17, 1.72, 0.72, 1.0, 0.86, 0.92);
      pushCircleXY(0.0, 0.0, 0.58, 0.08, 20, 0.26, 0.96, 0.64, 0.92);
      const f0 = 0.44, f1 = 2.45;
      const sx0 = bxDir * f0, sy0 = byDir * f0;
      const tx1 = bxDir * f1, ty1 = byDir * f1;
      pushLine(sx0, sy0, 0.24, tx1, ty1, 0.24, 1.0, 0.88, 0.18, 1.0);
      pushLine(sx0 - rxDir * 0.045, sy0 - ryDir * 0.045, 0.24, tx1 - rxDir * 0.02, ty1 - ryDir * 0.02, 0.24, 1.0, 0.88, 0.18, 0.95);
      pushLine(sx0 + rxDir * 0.045, sy0 + ryDir * 0.045, 0.24, tx1 + rxDir * 0.02, ty1 + ryDir * 0.02, 0.24, 1.0, 0.88, 0.18, 0.95);
      pushLine(tx1, ty1, 0.24, bxDir * (f1 - 0.56) - rxDir * 0.42, byDir * (f1 - 0.56) - ryDir * 0.42, 0.24, 1.0, 0.88, 0.18, 1.0);
      pushLine(tx1, ty1, 0.24, bxDir * (f1 - 0.56) + rxDir * 0.42, byDir * (f1 - 0.56) + ryDir * 0.42, 0.24, 1.0, 0.88, 0.18, 1.0);
      const cTipX = bxDir * (f1 + 0.50), cTipY = byDir * (f1 + 0.50);
      pushLine(bxDir * (f1 + 0.05) - rxDir * 0.38, byDir * (f1 + 0.05) - ryDir * 0.38, 0.11, cTipX, cTipY, 0.11, 1.0, 0.95, 0.55, 0.92);
      pushLine(bxDir * (f1 + 0.05) + rxDir * 0.38, byDir * (f1 + 0.05) + ryDir * 0.38, 0.11, cTipX, cTipY, 0.11, 1.0, 0.95, 0.55, 0.92);
      pushLine(-0.52, fovOriginY + 7.15, 0.10, 0.0, fovOriginY + 7.75, 0.10, 0.30, 0.92, 1.0, 0.80);
      pushLine( 0.52, fovOriginY + 7.15, 0.10, 0.0, fovOriginY + 7.75, 0.10, 0.30, 0.92, 1.0, 0.80);
    } else {
      const cYaw = Number.isFinite(latestBodyYawRad) ? latestBodyYawRad : 0.0;
      const cCos = Math.cos(cYaw), cSin = Math.sin(cYaw);
      const rotC = (lx, ly) => [lx * cCos + ly * cSin, -lx * cSin + ly * cCos];
      const pushRotWireBox = (x0, y0, z0, x1, y1, z1, r, g, b, a) => {
        const [a0, b0] = rotC(x0, y0), [a1, b1] = rotC(x1, y0);
        const [a2, b2] = rotC(x1, y1), [a3, b3] = rotC(x0, y1);
        pushLine(a0,b0,z0, a1,b1,z0, r,g,b,a); pushLine(a1,b1,z0, a2,b2,z0, r,g,b,a);
        pushLine(a2,b2,z0, a3,b3,z0, r,g,b,a); pushLine(a3,b3,z0, a0,b0,z0, r,g,b,a);
        pushLine(a0,b0,z1, a1,b1,z1, r,g,b,a); pushLine(a1,b1,z1, a2,b2,z1, r,g,b,a);
        pushLine(a2,b2,z1, a3,b3,z1, r,g,b,a); pushLine(a3,b3,z1, a0,b0,z1, r,g,b,a);
        pushLine(a0,b0,z0, a0,b0,z1, r,g,b,a); pushLine(a1,b1,z0, a1,b1,z1, r,g,b,a);
        pushLine(a2,b2,z0, a2,b2,z1, r,g,b,a); pushLine(a3,b3,z0, a3,b3,z1, r,g,b,a);
      };
      const rotLine = (lx0, ly0, z0, lx1, ly1, z1, r, g, b, a) => {
        const [x0, y0] = rotC(lx0, ly0), [x1, y1] = rotC(lx1, ly1);
        pushLine(x0, y0, z0, x1, y1, z1, r, g, b, a);
      };
      const egoHit = Boolean(s && s.l5ContactLocked);
      const egoAeb = Boolean(s && s.corroboratedAebFlag);
      const er = egoHit ? 1.00 : (egoAeb ? 1.00 : 0.28);
      const eg = egoHit ? 0.42 : (egoAeb ? 0.40 : 0.98);
      const eb = egoHit ? 0.92 : (egoAeb ? 0.38 : 0.52);
      pushTransBox(0.0, 0.0, 0.50, 1.00, 2.25, 0.38, 0.133, 0.773, 0.369, 0.34, er, eg, eb, 0.92, 0.85, cYaw);
      const [cabX, cabY] = rotC(0.0, -0.20);
      pushTransBox(cabX, cabY, 1.165, 0.82, 1.05, 0.285, 0.220, 0.920, 0.480, 0.30, 0.45, 1.00, 0.68, 0.88, 0.85, cYaw);
      pushRotWireBox(-1.0, -2.25, 0.12, 1.0, 2.25, 0.88, er, eg, eb, 0.95);
      pushRotWireBox(-0.82, -1.25, 0.88, 0.82, 0.85, 1.45, 0.45, 1.0, 0.65, 0.85);
      rotLine(-0.80, 1.05, 0.88,  0.80, 1.05, 0.88, 0.55, 0.92, 1.0, 0.92);
      rotLine(-0.80, 1.05, 0.88, -0.76, 0.65, 1.42, 0.55, 0.92, 1.0, 0.92);
      rotLine( 0.80, 1.05, 0.88,  0.76, 0.65, 1.42, 0.55, 0.92, 1.0, 0.92);
      rotLine(-0.88, 2.26, 0.55,  0.88, 2.26, 0.55, 1.0, 1.0, 0.92, 1.0);
      rotLine(-0.85,-2.26, 0.56,  0.85,-2.26, 0.56, 1.0, 0.24, 0.24, 0.95);
      rotLine(0.0, 1.0, 0.95,  0.0, 4.0, 0.24, 0.24, 0.98, 0.62, 1.0);
      rotLine(0.0, 4.0, 0.24, -0.62, 3.15, 0.24, 0.24, 0.98, 0.62, 1.0);
      rotLine(0.0, 4.0, 0.24,  0.62, 3.15, 0.24, 0.24, 0.98, 0.62, 1.0);
      rotLine(-0.72, 4.35, 0.11, 0.0, 5.15, 0.11, 0.35, 0.94, 1.0, 0.88);
      rotLine( 0.72, 4.35, 0.11, 0.0, 5.15, 0.11, 0.35, 0.94, 1.0, 0.88);
      pushLine(-0.56, fovOriginY + 7.15, 0.10, 0.0, fovOriginY + 7.80, 0.10, 0.30, 0.92, 1.0, 0.82);
      pushLine( 0.56, fovOriginY + 7.15, 0.10, 0.0, fovOriginY + 7.80, 0.10, 0.30, 0.92, 1.0, 0.82);
    }

    // 5) Glowing Curved Forward DWA Arcs + Translucent Ribbon Fills + Reverse Arc (1:1 Swift :818-950)
    if (s && showArcs) {
      const fwdArcs = Array.isArray(s.fwdArcClearM) ? s.fwdArcClearM : [];
      const cmdIdx = Number.isFinite(Number(s.cmdArcIdx)) ? Number(s.cmdArcIdx) : -1;
      const bestIdx = Number.isFinite(Number(s.bestFwdArcIdx)) ? Number(s.bestFwdArcIdx) : 3;
      const cmdBlocked = Boolean(s.cmdArcBlocked);
      const horizonM = Math.max(7.5, Math.min(28.0, Number(s.dwaHorizonM) || 7.5));

      const evalFwdArc = (kappa, sDist) => {
        if (Math.abs(kappa) < 1e-5) return { x: 0.0, y: egoHalfL + sDist, nx: 1.0, ny: 0.0, ang: 0.0 };
        const rRad = 1.0 / kappa;
        const ang = sDist * kappa;
        return { x: rRad * (1.0 - Math.cos(ang)), y: egoHalfL + rRad * Math.sin(ang), nx: Math.cos(ang), ny: -Math.sin(ang), ang };
      };

      for (let i = 0; i < Math.min(7, fwdArcs.length); i++) {
        const kappa = FWD_CURVS[i];
        const clearM = Math.max(0.25, Number(fwdArcs[i]) || 0.25);
        const isCmd = (i === cmdIdx);
        const isBest = (i === bestIdx);
        let ar, ag, ab, aa, rr = 0, rg = 0, rb = 0, ra = 0, hasRib = false;
        if (isCmd) {
          if (cmdBlocked) {
            ar = 1.00; ag = 0.26; ab = 0.32; aa = 1.00;
            rr = 1.00; rg = 0.22; rb = 0.28; ra = 0.48; hasRib = true;
          } else {
            ar = 0.18; ag = 1.00; ab = 0.58; aa = 1.00;
            rr = 0.16; rg = 0.95; rb = 0.52; ra = 0.44; hasRib = true;
          }
        } else if (isBest) {
          ar = 0.20; ag = 0.94; ab = 1.00; aa = 1.00;
          rr = 0.18; rg = 0.88; rb = 1.00; ra = 0.38; hasRib = true;
        } else {
          ar = 0.36; ag = 0.64; ab = 0.82; aa = 0.50;
        }

        const stepS = 0.50;
        const maxS = Math.min(clearM, horizonM);
        let prev = evalFwdArc(kappa, 0.0);
        for (let sd = stepS; sd <= maxS + 0.01; sd += stepS) {
          const sc = Math.min(sd, maxS);
          if (Math.abs(kappa) >= 1e-5 && Math.abs(sc * kappa) > 1.65) break;
          const cur = evalFwdArc(kappa, sc);
          if (cur.y < 32.0 && Math.abs(cur.x) <= 12.0) {
            const zH = isCmd ? 0.075 : (isBest ? 0.068 : 0.052);
            pushLine(prev.x, prev.y, zH, cur.x, cur.y, zH, ar, ag, ab, aa);
            if (isCmd || isBest) {
              const wRail = isCmd ? 0.09 : 0.06;
              pushLine(prev.x - prev.nx * wRail, prev.y - prev.ny * wRail, zH, cur.x - cur.nx * wRail, cur.y - cur.ny * wRail, zH, ar, ag, ab, aa);
              pushLine(prev.x + prev.nx * wRail, prev.y + prev.ny * wRail, zH, cur.x + cur.nx * wRail, cur.y + cur.ny * wRail, zH, ar, ag, ab, aa);
              if (hasRib) {
                const midX = 0.5 * (prev.x + cur.x), midY = 0.5 * (prev.y + cur.y);
                const segAng = 0.5 * (prev.ang + cur.ang);
                pushTransBox(midX, midY, 0.052, isCmd ? 0.14 : 0.10, 0.22, 0.014, rr, rg, rb, ra, ar, ag, ab, 1.0, 0.45, segAng);
              }
              if (isCmd && isBest) {
                pushLine(prev.x, prev.y, 0.092, cur.x, cur.y, 0.092, 0.36, 0.96, 1.00, 1.00);
              }
            }
          }
          prev = cur;
          if (sc >= maxS) break;
        }
        // Red termination barrier frame when cmdArc is blocked
        if (isCmd && cmdBlocked && prev.y < 32.0 && Math.abs(prev.x) <= 12.0) {
          const wB = 0.48;
          const xL = prev.x - prev.nx * wB, yL = prev.y - prev.ny * wB;
          const xR = prev.x + prev.nx * wB, yR = prev.y + prev.ny * wB;
          pushLine(xL, yL, 0.12, xR, yR, 0.12, 1.0, 0.24, 0.30, 1.0);
          pushLine(xL, yL, 0.52, xR, yR, 0.52, 1.0, 0.24, 0.30, 1.0);
          pushLine(xL, yL, 0.12, xL, yL, 0.52, 1.0, 0.24, 0.30, 1.0);
          pushLine(xR, yR, 0.12, xR, yR, 0.52, 1.0, 0.24, 0.30, 1.0);
        }
      }

      // Best Reverse Arc (`bestRevDir ∈ {-1, 0, +1}`)
      const revDir = Number(s.bestRevDir) || 0;
      const revKappa = revDir * 0.24;
      const revClear = Math.max(0.0, Math.min(3.8, Number(s.bestRevClearM) || 0.0));
      if (revClear >= 0.35) {
        let pX = 0.0, pY = -egoHalfL;
        for (let sd = 0.30; sd <= revClear + 0.01; sd += 0.30) {
          const sc = Math.min(sd, revClear);
          let cX, cY;
          if (Math.abs(revKappa) < 1e-5) { cX = 0.0; cY = -egoHalfL - sc; }
          else { const rRad = 1.0 / revKappa; const ang = sc * revKappa; cX = rRad * (1.0 - Math.cos(ang)); cY = -egoHalfL - rRad * Math.sin(ang); }
          if (cY > -12.0 && Math.abs(cX) <= 12.0) pushLine(pX, pY, 0.06, cX, cY, 0.06, 0.24, 0.94, 0.72, 0.85);
          pX = cX; pY = cY;
          if (sc >= revClear) break;
        }
      }
    }

    if (s && Array.isArray(s.tracks)) {
      for (let ti = 0; ti < s.tracks.length; ti++) {
        const tr = s.tracks[ti];
        if (!tr || typeof tr !== 'object') continue;
        const lx = Number(tr.lat ?? tr.x ?? 0);
        const ly = Number(tr.fwd ?? tr.y ?? 0);
        if (!Number.isFinite(lx) || !Number.isFinite(ly)) continue;
        const hw = Number(tr.halfW) || 0.95, hl = Number(tr.halfL) || 2.1;
        pushWireBox(lx - hw, ly - hl, 0.10, lx + hw, ly + hl, 1.55, 1.0, 0.78, 0.15, 0.95);
        const vx = Number(tr.vLat ?? tr.vx ?? 0), vy = Number(tr.vFwd ?? tr.vy ?? 0);
        if (Math.hypot(vx, vy) > 0.3) {
          pushLine(lx, ly, 1.60, lx + vx * 0.8, ly + vy * 0.8, 1.60, 1.0, 0.88, 0.25, 0.98);
        }
      }
    }

    // 6) Glowing 3D Locked Target Beacon (Gold=car, Cyan=waypoint, Magenta=paynspray)
    const lt = latestTarget;
    if (lt && lt.active) {
      const rawFwd = Number(lt.fwdM), rawLat = Number(lt.latM);
      if (Number.isFinite(rawFwd) && Number.isFinite(rawLat)) {
        const ty = Math.max(-11.5, Math.min(31.5, rawFwd));
        const tx = Math.max(-11.5, Math.min(11.5, rawLat));
        const [br, bg, bb] = targetKindPalette(lt.kind);
        const pB = 0.5 + 0.5 * Math.sin(pulsePhase * Math.PI * 2.0);
        pushTransBox(tx, ty, 2.13, 0.42, 0.42, 2.07, br, bg, bb, 0.32 + 0.14 * pB, 1.0, 1.0, 1.0, 0.85, 0.80, 0.0);
        pushOpaqueBox(tx, ty, 2.205, 0.14, 0.14, 2.145, Math.min(1, br * 1.15 + 0.15), Math.min(1, bg * 1.15 + 0.15), Math.min(1, bb * 1.15 + 0.15), 1.0, 1.0, 1.0, 1.0, 0.95, 0.90, 0.0);
        const crownZ = 4.78 + 0.28 * pB;
        pushOpaqueBox(tx, ty, crownZ, 0.42, 0.42, 0.23, br, bg, bb, 1.0, 1.0, 1.0, 1.0, 0.95, 1.0, pulsePhase * Math.PI * 2.0);
        pushWireBox(tx - 0.44, ty - 0.44, 0.06, tx + 0.44, ty + 0.44, 4.20, br, bg, bb, 0.88);
        pushCircleXY(tx, ty, 0.72 + 0.42 * pB, 0.10, 24, br, bg, bb, 0.95);
        pushCircleXY(tx, ty, 1.45 + 0.58 * (1.0 - pB), 0.09, 24, br, bg, bb, 0.55);
        pushLine(tx - 0.95, ty, 0.11, tx + 0.95, ty, 0.11, br, bg, bb, 0.85);
        pushLine(tx, ty - 0.95, 0.11, tx, ty + 0.95, 0.11, br, bg, bb, 0.85);
        const sOriginY = egoHalfL * 0.90;
        const sDx = tx, sDy = ty - sOriginY;
        const sLen = Math.hypot(sDx, sDy);
        if (sLen > 0.25) {
          for (let ds = 0; ds < sLen; ds += 1.15) {
            const t0 = ds / sLen, t1 = Math.min(1.0, (ds + 0.65) / sLen);
            pushLine(sDx * t0, sOriginY + sDy * t0, 0.42, sDx * t1, sOriginY + sDy * t1, 0.42, br, bg, bb, 0.84);
          }
        }
      }
    }

    // 7) Projected Planned Path / Nav Route Floor Ribbon + Chevron Ticks
    const pp = latestPlannedPath;
    if (pp && Array.isArray(pp.points) && pp.points.length >= 2) {
      const isFsmPath = (String(pp.source || '').toLowerCase() === 'fsm');
      const pulseP = 0.5 + 0.5 * Math.sin(pulsePhase * Math.PI * 2.0);
      const fr = isFsmPath ? 0.08 : 0.10;
      const fg = isFsmPath ? 0.98 : 0.94;
      const fb = isFsmPath ? 0.64 : 0.82;
      const fa = (isFsmPath ? 0.34 : 0.28) + 0.10 * pulseP;
      const rr = isFsmPath ? 0.42 : 0.36;
      const rg = 1.00;
      const rb = isFsmPath ? 0.78 : 0.92;
      const ribHalfW = isOnFoot ? 0.20 : 0.30;
      const chevHalfW = isOnFoot ? 0.28 : 0.40;
      const chevBack = isOnFoot ? 0.32 : 0.46;
      const chevStepM = isOnFoot ? 1.15 : 1.45;
      const zRib = 0.095, zCore = 0.125;

      const pts = [];
      for (let i = 0; i < Math.min(16, pp.points.length); i++) {
        const pair = pp.points[i];
        if (!Array.isArray(pair) || pair.length < 2) continue;
        const f = Number(pair[0]), l = Number(pair[1]);
        if (!Number.isFinite(f) || !Number.isFinite(l)) continue;
        pts.push([Math.max(-11.8, Math.min(11.8, l)), Math.max(-11.8, Math.min(31.8, f))]);
      }
      let arcAcc = 0.0, nextChevAt = 0.85;
      for (let i = 0; i + 1 < pts.length; i++) {
        const [ax, ay] = pts[i], [bx, by] = pts[i + 1];
        const dx = bx - ax, dy = by - ay;
        const segLen = Math.hypot(dx, dy);
        if (segLen < 0.04) continue;
        const tx = dx / segLen, ty = dy / segLen;
        const nx = -ty, ny = tx;
        triTransCount = pushQuad(
          triTransBuf, triTransCount, MAX_TRI_TRANS_VERTS,
          ax - nx * ribHalfW, ay - ny * ribHalfW, zRib,
          ax + nx * ribHalfW, ay + ny * ribHalfW, zRib,
          bx + nx * ribHalfW, by + ny * ribHalfW, zRib,
          bx - nx * ribHalfW, by - ny * ribHalfW, zRib,
          fr, fg, fb, fa
        );
        pushLine(ax - nx * ribHalfW, ay - ny * ribHalfW, zRib + 0.015, bx - nx * ribHalfW, by - ny * ribHalfW, zRib + 0.015, rr, rg, rb, 0.94);
        pushLine(ax + nx * ribHalfW, ay + ny * ribHalfW, zRib + 0.015, bx + nx * ribHalfW, by + ny * ribHalfW, zRib + 0.015, rr, rg, rb, 0.94);
        pushLine(ax, ay, zCore, bx, by, zCore, 0.84, 1.00, 0.95, 0.98);
        while (nextChevAt <= arcAcc + segLen - 0.15) {
          const dLoc = Math.max(0.0, nextChevAt - arcAcc);
          const tipX = ax + tx * dLoc, tipY = ay + ty * dLoc;
          const baseX = tipX - tx * chevBack, baseY = tipY - ty * chevBack;
          pushLine(baseX - nx * chevHalfW, baseY - ny * chevHalfW, zCore + 0.015, tipX, tipY, zCore + 0.015, 0.78, 1.00, 0.92, 0.96);
          pushLine(baseX + nx * chevHalfW, baseY + ny * chevHalfW, zCore + 0.015, tipX, tipY, zCore + 0.015, 0.78, 1.00, 0.92, 0.96);
          nextChevAt += chevStepM;
        }
        arcAcc += segLen;
      }
      if (pts.length >= 2) {
        const [px0, py0] = pts[pts.length - 2], [px1, py1] = pts[pts.length - 1];
        const edx = px1 - px0, edy = py1 - py0;
        const eLen = Math.hypot(edx, edy);
        if (eLen > 0.04) {
          const tx = edx / eLen, ty = edy / eLen, nx = -ty, ny = tx;
          const hb = chevBack * 1.25, hw = chevHalfW * 1.30;
          const bx = px1 - tx * hb, by = py1 - ty * hb;
          pushLine(bx - nx * hw, by - ny * hw, zCore + 0.02, px1, py1, zCore + 0.02, 0.86, 1.00, 0.96, 1.0);
          pushLine(bx + nx * hw, by + ny * hw, zCore + 0.02, px1, py1, zCore + 0.02, 0.86, 1.00, 0.96, 1.0);
          pushCircleXY(px1, py1, isOnFoot ? 0.34 : 0.46, zCore + 0.01, 14, rr, rg, rb, 0.90);
        }
      }
    }

    // Upload GPU buffers for active tier
    if (renderTier === 'webgl2') {
      gl.bindBuffer(gl.ARRAY_BUFFER, glOpaqueInstVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, opaqueInst.subarray(0, opaqueBoxCount * INST_STRIDE));
      gl.bindBuffer(gl.ARRAY_BUFFER, glTransInstVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, transInst.subarray(0, transBoxCount * INST_STRIDE));
      gl.bindBuffer(gl.ARRAY_BUFFER, glLineVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, lineBuf.subarray(0, lineCount * VTX_STRIDE));
      gl.bindBuffer(gl.ARRAY_BUFFER, glTriTransVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, triTransBuf.subarray(0, triTransCount * VTX_STRIDE));
    } else if (renderTier === 'webgl1') {
      gl1OpaqueCount = expandInstancesToTris(opaqueInst, opaqueBoxCount, gl1OpaqueBuf, MAX_GL1_VERTS);
      gl1TransCount = expandInstancesToTris(transInst, transBoxCount, gl1TransBuf, MAX_GL1_VERTS);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl1OpaqueVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, gl1OpaqueBuf.subarray(0, gl1OpaqueCount * VTX_STRIDE));
      gl.bindBuffer(gl.ARRAY_BUFFER, gl1TransVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, gl1TransBuf.subarray(0, gl1TransCount * VTX_STRIDE));
      gl.bindBuffer(gl.ARRAY_BUFFER, glLineVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, lineBuf.subarray(0, lineCount * VTX_STRIDE));
      gl.bindBuffer(gl.ARRAY_BUFFER, glTriTransVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, triTransBuf.subarray(0, triTransCount * VTX_STRIDE));
    } else {
      if (!gl1OpaqueBuf) gl1OpaqueBuf = new Float32Array(MAX_GL1_VERTS * VTX_STRIDE);
      if (!gl1TransBuf) gl1TransBuf = new Float32Array(MAX_GL1_VERTS * VTX_STRIDE);
      gl1OpaqueCount = expandInstancesToTris(opaqueInst, opaqueBoxCount, gl1OpaqueBuf, MAX_GL1_VERTS);
      gl1TransCount = expandInstancesToTris(transInst, transBoxCount, gl1TransBuf, MAX_GL1_VERTS);
    }

    updateEngineHud();
    meshDirty = false;
  }

  function resizeCanvas() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(100, Math.round(stage.clientWidth * dpr));
    const h = Math.max(100, Math.round(stage.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      if (gl) gl.viewport(0, 0, w, h);
    }
  }

  function drawLineBuf(vbo, mode, count) {
    if (count <= 0) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.enableVertexAttribArray(aLinePos);
    gl.vertexAttribPointer(aLinePos, 3, gl.FLOAT, false, VTX_STRIDE * 4, 0);
    gl.enableVertexAttribArray(aLineCol);
    gl.vertexAttribPointer(aLineCol, 4, gl.FLOAT, false, VTX_STRIDE * 4, 12);
    gl.drawArrays(mode, 0, count);
  }

  function drawWebGL2(mvp) {
    gl.clearColor(0.024, 0.043, 0.078, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);

    // Pass 1: Opaque instanced beveled 3D voxel boxes
    gl.useProgram(boxProg);
    gl.uniformMatrix4fv(uBoxMvp, false, mvp);
    gl.uniform3f(uBoxCamPos, eyeOut[0], eyeOut[1], eyeOut[2]);
    gl.uniform3f(uBoxFogCol, 0.024, 0.043, 0.078);
    gl.uniform1f(uBoxBrick, showBrickSeams ? 1.0 : 0.0);
    gl.uniform1f(uBoxDz, latestDzM || DZ_M);
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    if (opaqueBoxCount > 0) {
      gl.bindVertexArray(vaoOpaque);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, opaqueBoxCount);
      gl.bindVertexArray(null);
    }

    // Pass 2: Grid lines, DWA rails, FOV fan, Planned Path ribbon
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.useProgram(lineProg);
    gl.uniformMatrix4fv(uLineMvp, false, mvp);
    gl.uniform3f(uLineCamPos, eyeOut[0], eyeOut[1], eyeOut[2]);
    gl.uniform3f(uLineFogCol, 0.024, 0.043, 0.078);
    drawLineBuf(glLineVbo, gl.LINES, lineCount);
    drawLineBuf(glTriTransVbo, gl.TRIANGLES, triTransCount);

    // Pass 3: Translucent instanced beveled 3D boxes (Overhead ceilings, Ego chassis, DWA ribbon fills, Beacon beam)
    if (transBoxCount > 0) {
      gl.useProgram(boxProg);
      gl.bindVertexArray(vaoTrans);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, transBoxCount);
      gl.bindVertexArray(null);
    }
    gl.depthMask(true);
  }

  function drawWebGL1(mvp) {
    gl.clearColor(0.024, 0.043, 0.078, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.useProgram(lineProg);
    gl.uniformMatrix4fv(uLineMvp, false, mvp);
    gl.uniform3f(uLineCamPos, eyeOut[0], eyeOut[1], eyeOut[2]);
    gl.uniform3f(uLineFogCol, 0.024, 0.043, 0.078);

    gl.disable(gl.BLEND);
    gl.depthMask(true);
    drawLineBuf(gl1OpaqueVbo, gl.TRIANGLES, gl1OpaqueCount);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    drawLineBuf(glLineVbo, gl.LINES, lineCount);
    drawLineBuf(glTriTransVbo, gl.TRIANGLES, triTransCount);
    drawLineBuf(gl1TransVbo, gl.TRIANGLES, gl1TransCount);
    gl.depthMask(true);
  }

  function drawCanvas2DFallback(mvp) {
    if (!ctx2d) return;
    const W = canvas.width, H = canvas.height;
    ctx2d.fillStyle = '#060b14';
    ctx2d.fillRect(0, 0, W, H);
    const proj = (x, y, z) => {
      const cx = mvp[0]*x + mvp[4]*y + mvp[8]*z + mvp[12];
      const cy = mvp[1]*x + mvp[5]*y + mvp[9]*z + mvp[13];
      const cw = mvp[3]*x + mvp[7]*y + mvp[11]*z + mvp[15];
      if (cw <= 0.1) return null;
      return [(cx / cw * 0.5 + 0.5) * W, (0.5 - cy / cw * 0.5) * H, cw];
    };
    const tris = [];
    const collectBuf = (buf, cnt) => {
      if (!buf) return;
      for (let i = 0; i < cnt; i += 3) {
        const o0 = i * VTX_STRIDE, o1 = (i + 1) * VTX_STRIDE, o2 = (i + 2) * VTX_STRIDE;
        const p0 = proj(buf[o0], buf[o0+1], buf[o0+2]);
        const p1 = proj(buf[o1], buf[o1+1], buf[o1+2]);
        const p2 = proj(buf[o2], buf[o2+1], buf[o2+2]);
        if (!p0 || !p1 || !p2) continue;
        const depth = (p0[2] + p1[2] + p2[2]) * 0.3333;
        tris.push([depth, p0[0], p0[1], p1[0], p1[1], p2[0], p2[1],
          Math.round(buf[o0+3]*255), Math.round(buf[o0+4]*255), Math.round(buf[o0+5]*255), buf[o0+6]]);
      }
    };
    collectBuf(gl1OpaqueBuf, gl1OpaqueCount);
    collectBuf(triTransBuf, triTransCount);
    collectBuf(gl1TransBuf, gl1TransCount);
    tris.sort((a, b) => b[0] - a[0]);
    for (let i = 0; i < tris.length; i++) {
      const t = tris[i];
      ctx2d.fillStyle = `rgba(${t[7]},${t[8]},${t[9]},${t[10].toFixed(2)})`;
      ctx2d.beginPath();
      ctx2d.moveTo(t[1], t[2]); ctx2d.lineTo(t[3], t[4]); ctx2d.lineTo(t[5], t[6]);
      ctx2d.closePath(); ctx2d.fill();
    }
    ctx2d.lineWidth = Math.max(1, (window.devicePixelRatio || 1));
    for (let i = 0; i < lineCount; i += 2) {
      const o0 = i * VTX_STRIDE, o1 = (i + 1) * VTX_STRIDE;
      const p0 = proj(lineBuf[o0], lineBuf[o0+1], lineBuf[o0+2]);
      const p1 = proj(lineBuf[o1], lineBuf[o1+1], lineBuf[o1+2]);
      if (!p0 || !p1) continue;
      ctx2d.strokeStyle = `rgba(${Math.round(lineBuf[o0+3]*255)},${Math.round(lineBuf[o0+4]*255)},${Math.round(lineBuf[o0+5]*255)},${lineBuf[o0+6].toFixed(2)})`;
      ctx2d.beginPath();
      ctx2d.moveTo(p0[0], p0[1]); ctx2d.lineTo(p1[0], p1[1]);
      ctx2d.stroke();
    }
  }

  function renderFrame() {
    resizeCanvas();
    const k = 0.22;
    cam.yaw += (camTarget.yaw - cam.yaw) * k;
    cam.pitch += (camTarget.pitch - cam.pitch) * k;
    cam.dist += (camTarget.dist - cam.dist) * k;
    cam.tx += (camTarget.tx - cam.tx) * k;
    cam.ty += (camTarget.ty - cam.ty) * k;
    cam.tz += (camTarget.tz - cam.tz) * k;

    const nowMs = performance.now();
    pulsePhase = (nowMs * 0.00085) % 1.0;
    const hasPulseAnim = Boolean(
      (latestSnap && latestSnap.l5ContactLocked) ||
      (latestTarget && latestTarget.active) ||
      (latestPlannedPath && latestPlannedPath.points && latestPlannedPath.points.length >= 2)
    );
    if (!paused && hasPulseAnim && (nowMs - lastPulseMeshTs) > 85) {
      meshDirty = true;
      lastPulseMeshTs = nowMs;
    }

    if (meshDirty) rebuildMesh();
    const mvp = buildMVP(canvas.width / Math.max(1, canvas.height));
    if (renderTier === 'webgl2') drawWebGL2(mvp);
    else if (renderTier === 'webgl1') drawWebGL1(mvp);
    else drawCanvas2DFallback(mvp);
    requestAnimationFrame(renderFrame);
  }

  // ============================================================================
  // Interactive Orbit / Pan / Zoom + Presets (Mouse + Touch)
  // ============================================================================
  let dragMode = null, lastX = 0, lastY = 0, pinchDist = 0;

  function syncPresetButtons() {
    const b3 = document.getElementById('btnMode3d');
    const bIso = document.getElementById('btnModeIso');
    const b2 = document.getElementById('btnMode2d');
    const rb = document.getElementById('btnResetFollow');
    const mb3 = document.getElementById('bevMobBtn3d');
    const mb2 = document.getElementById('bevMobBtn2d');
    if (b3) b3.classList.toggle('on', camPreset === 'follow');
    if (bIso) bIso.classList.toggle('on', camPreset === 'iso45');
    if (b2) b2.classList.toggle('on', camPreset === 'top2d');
    if (mb3) mb3.classList.toggle('on', camPreset === 'follow' || camPreset === 'iso45');
    if (mb2) mb2.classList.toggle('on', camPreset === 'top2d');
    if (rb) {
      if (camPreset === 'manual') {
        rb.textContent = '↺ 重置 (手動)';
        rb.style.borderColor = '#f59e0b';
        rb.style.color = '#fde047';
      } else {
        rb.textContent = '↺ 重置';
        rb.style.borderColor = '';
        rb.style.color = '';
      }
    }
  }

  function applyFollowPitchTarget() {
    if (!followMode || camPreset !== 'follow') return;
    const baseDeg = 28.0;
    const effDeg = Math.max(18.0, Math.min(86.0, baseDeg - followPitchEmaDeg));
    const tTop = effDeg > 40.0 ? Math.min(1.0, (effDeg - 40.0) / 46.0) : 0.0;
    camTarget.yaw = DEF_3D.yaw;
    camTarget.pitch = effDeg * Math.PI / 180.0;
    camTarget.dist = DEF_3D.dist + tTop * 8.5;
    camTarget.tx = DEF_3D.tx;
    camTarget.ty = DEF_3D.ty;
    camTarget.tz = DEF_3D.tz;
  }

  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('dblclick', e => {
    e.preventDefault();
    window.resetCamera();
  });
  canvas.addEventListener('mousedown', e => {
    dragMode = (e.button === 2 || e.shiftKey) ? 'pan' : 'orbit';
    lastX = e.clientX; lastY = e.clientY;
    canvas.classList.add('dragging');
  });
  window.addEventListener('mouseup', () => { dragMode = null; canvas.classList.remove('dragging'); });
  window.addEventListener('mousemove', e => {
    if (!dragMode) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    if (Math.abs(dx) > 0.5 || Math.abs(dy) > 0.5) {
      followMode = false;
      camPreset = 'manual';
      syncPresetButtons();
    }
    if (dragMode === 'orbit') {
      camTarget.yaw -= dx * 0.0075;
      camTarget.pitch = Math.max(0.14, Math.min(1.568, camTarget.pitch + dy * 0.0075));
    } else {
      const sc = camTarget.dist * 0.0022;
      const cy = Math.cos(camTarget.yaw), sy = Math.sin(camTarget.yaw);
      camTarget.tx = Math.max(-18, Math.min(18, camTarget.tx - dx * sc * cy - dy * sc * sy));
      camTarget.ty = Math.max(-16, Math.min(34, camTarget.ty - dx * sc * sy + dy * sc * cy));
    }
  });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    followMode = false;
    if (camPreset === 'follow') camPreset = 'manual';
    syncPresetButtons();
    const factor = e.deltaY > 0 ? 1.09 : 0.91;
    camTarget.dist = Math.max(7.0, Math.min(72.0, camTarget.dist * factor));
  }, { passive: false });

  let lastTapTs = 0, lastTapX = 0, lastTapY = 0;
  canvas.addEventListener('touchstart', e => {
    if (e.touches.length === 1) {
      const now = performance.now();
      const tx = e.touches[0].clientX, ty = e.touches[0].clientY;
      if (now - lastTapTs < 300 && Math.hypot(tx - lastTapX, ty - lastTapY) < 36) {
        lastTapTs = 0;
        window.resetCamera();
      } else {
        lastTapTs = now; lastTapX = tx; lastTapY = ty;
      }
      dragMode = 'orbit';
      lastX = tx; lastY = ty;
    } else if (e.touches.length === 2) {
      lastTapTs = 0;
      dragMode = 'pinch';
      pinchDist = Math.hypot(
        e.touches[0].clientX - e.touches[1].clientX,
        e.touches[0].clientY - e.touches[1].clientY
      );
    }
  }, { passive: true });
  canvas.addEventListener('touchmove', e => {
    if (e.touches.length === 1 && dragMode === 'orbit') {
      e.preventDefault();
      followMode = false;
      camPreset = 'manual';
      syncPresetButtons();
      const dx = e.touches[0].clientX - lastX, dy = e.touches[0].clientY - lastY;
      lastX = e.touches[0].clientX; lastY = e.touches[0].clientY;
      camTarget.yaw -= dx * 0.0085;
      camTarget.pitch = Math.max(0.14, Math.min(1.568, camTarget.pitch + dy * 0.0085));
    } else if (e.touches.length === 2 && dragMode === 'pinch') {
      e.preventDefault();
      followMode = false;
      if (camPreset === 'follow') camPreset = 'manual';
      syncPresetButtons();
      const nd = Math.hypot(
        e.touches[0].clientX - e.touches[1].clientX,
        e.touches[0].clientY - e.touches[1].clientY
      );
      if (pinchDist > 5 && nd > 5) {
        camTarget.dist = Math.max(7.0, Math.min(72.0, camTarget.dist * (pinchDist / nd)));
        pinchDist = nd;
      }
    }
  }, { passive: false });
  canvas.addEventListener('touchend', () => { dragMode = null; });

  window.setCameraPreset = (preset) => {
    if (preset === 'iso45') {
      camPreset = 'iso45';
      followMode = false;
      Object.assign(camTarget, DEF_ISO);
    } else if (preset === 'top2d') {
      camPreset = 'top2d';
      followMode = false;
      Object.assign(camTarget, DEF_2D);
    } else {
      camPreset = 'follow';
      followMode = true;
      Object.assign(camTarget, DEF_3D);
      applyFollowPitchTarget();
    }
    syncPresetButtons();
  };
  window.setViewMode = (mode) => window.setCameraPreset(mode === '2d' ? 'top2d' : 'follow');
  window.resetCamera = () => window.setCameraPreset('follow');
  window.toggleOverhead = () => {
    showOverhead = !showOverhead;
    const b = document.getElementById('btnOverhead');
    if (b) { b.textContent = showOverhead ? '🏢 高架: ON' : '🏢 高架: OFF'; b.classList.toggle('on', showOverhead); }
    const mb = document.getElementById('bevMobOvBtn');
    if (mb) mb.classList.toggle('on', showOverhead);
    meshDirty = true;
  };
  window.toggleArcs = () => {
    showArcs = !showArcs;
    const b = document.getElementById('btnArcs');
    if (b) { b.textContent = showArcs ? '↪ 弧線: ON' : '↪ 弧線: OFF'; b.classList.toggle('on', showArcs); }
    const mb = document.getElementById('bevMobArcBtn');
    if (mb) mb.classList.toggle('on', showArcs);
    meshDirty = true;
  };
  window.toggleHud = () => {
    const on = document.body.classList.toggle('show-hud');
    const b = document.getElementById('btnToggleHud');
    if (b) b.classList.toggle('on', on);
    const mb = document.getElementById('bevMobHudBtn');
    if (mb) mb.classList.toggle('on', on);
  };
  window.toggleBevMobMenu = (ev) => {
    if (ev) ev.stopPropagation();
    const m = document.getElementById('bevMobMenu');
    if (m) m.classList.toggle('open');
  };
  window.closeBevMobMenu = () => {
    const m = document.getElementById('bevMobMenu');
    if (m) m.classList.remove('open');
  };
  document.addEventListener('click', (ev) => {
    const m = document.getElementById('bevMobMenu');
    const btn = document.getElementById('bevMobMenuBtn');
    if (m && m.classList.contains('open') && !m.contains(ev.target) && ev.target !== btn) {
      m.classList.remove('open');
    }
  });
  window.toggleBevMobTile = (tileEl) => {
    if (!tileEl) return;
    const was = tileEl.classList.contains('expanded');
    ['bevMobTileDepth', 'bevMobTileSeg'].forEach(id => {
      const el = document.getElementById(id);
      if (el) {
        el.classList.remove('expanded');
        const ic = el.querySelector('.bm-tile-ic');
        if (ic) ic.textContent = '⤢';
      }
    });
    if (!was) {
      tileEl.classList.add('expanded');
      const ic = tileEl.querySelector('.bm-tile-ic');
      if (ic) ic.textContent = '⤡';
    }
  };
  window.toggleBrickSeams = () => {
    showBrickSeams = !showBrickSeams;
    const b = document.getElementById('btnBrick');
    if (b) b.classList.toggle('on', showBrickSeams);
  };
  function syncSharpButton(engineStr) {
    const hasEng = Boolean(engineStr && String(engineStr).trim());
    const isSharp = hasEng ? String(engineStr).toUpperCase().includes('SHARP') : sharpV2EnabledState;
    const b = document.getElementById('btnSharpV2');
    if (b) {
      b.textContent = isSharp ? '⚡ V2_SHARP' : '⚡ DAV2';
      b.classList.toggle('sharp-on', isSharp);
    }
    const mb = document.getElementById('bevMobSharpBtn');
    if (mb) {
      mb.textContent = isSharp ? '⚡ V2_SHARP' : '⚡ DAV2';
      mb.classList.toggle('on', isSharp);
    }
  }
  window.toggleSharpDepthV2 = async () => {
    if (sharpV2Toggling) return;
    sharpV2Toggling = true;
    const b = document.getElementById('btnSharpV2');
    const nextVal = !sharpV2EnabledState;
    if (b) b.disabled = true;
    try {
      const r = await fetch('/api/v3/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sharpDepthV2Enabled: nextVal }),
      });
      if (r.ok) {
        const res = await r.json();
        if (typeof res.sharpDepthV2Enabled === 'boolean') sharpV2EnabledState = res.sharpDepthV2Enabled;
        else sharpV2EnabledState = nextVal;
        syncSharpButton(res.activeDepthEngine || (sharpV2EnabledState ? 'V2_SHARP' : 'DAV2'));
        schedulePoll(30);
      }
    } catch (_) {
      // ignore transient network error
    } finally {
      sharpV2Toggling = false;
      if (b) b.disabled = false;
    }
  };
  window.startPerceptionOnly = async () => {
    const btns = [
      document.getElementById('btnStartPerception'),
      document.getElementById('btnCtrlPerc'),
      document.getElementById('bevMobPercBtn'),
    ].filter(Boolean);
    btns.forEach(b => { b.disabled = true; });
    const mobB = document.getElementById('bevMobPercBtn');
    if (mobB) mobB.textContent = '啟動中…';
    try {
      const r = await fetch('/api/v3/perception/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: '{}',
      });
      if (r.ok) {
        schedulePoll(60);
      } else {
        btns.forEach(b => { b.disabled = false; });
        if (mobB) mobB.textContent = '開啟感知';
      }
    } catch (_) {
      btns.forEach(b => { b.disabled = false; });
      if (mobB) mobB.textContent = '開啟感知';
    }
  };
  window.togglePause = () => {
    paused = !paused;
    const b = document.getElementById('btnPause');
    if (b) { b.textContent = paused ? '▶ 繼續' : '⏸ 暫停'; b.classList.toggle('on', paused); }
    if (!paused) schedulePoll(10);
  };

  window.addEventListener('message', ev => {
    if (ev.origin !== window.location.origin || !ev.data) return;
    if (ev.data.type === 'bev3d_vis') {
      hostVisible = Boolean(ev.data.active);
      if (hostVisible && !paused) schedulePoll(20);
    } else if (ev.data.type === 'bev3d_preset') {
      const p = String(ev.data.preset || 'follow');
      if (p === 'reset') window.resetCamera();
      else window.setCameraPreset(p);
    } else if (ev.data.type === 'bev3d_clean') {
      document.body.classList.toggle('clean', Boolean(ev.data.clean));
    }
  });
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && hostVisible && !paused) schedulePoll(20);
  });

  // ============================================================================
  // Live ~12 Hz Non-Blocking Poller (`/api/v3/bev25cm?slim=1`)
  // ============================================================================
  function setStatusPills(stateKind, stateTxt, depthTxt, gpuTxt, aneTxt, fpsTxt) {
    for (const id of ['topStatePill', 'embStatePill']) {
      const el = document.getElementById(id);
      if (el) { el.className = 'pill ' + stateKind; el.textContent = stateTxt; }
    }
    for (const id of ['topDepthPill', 'embDepthPill']) {
      const el = document.getElementById(id);
      if (el) {
        el.textContent = depthTxt;
        el.className = 'pill ' + (depthTxt.includes('V2_SHARP') ? 'sharp' : '');
      }
    }
    for (const id of ['topGpuPill', 'embGpuPill']) {
      const el = document.getElementById(id);
      if (el) el.textContent = gpuTxt;
    }
    for (const id of ['topAnePill', 'embAnePill']) {
      const el = document.getElementById(id);
      if (el) el.textContent = aneTxt;
    }
    const fp = document.getElementById('embFpsPill');
    if (fp && fpsTxt) fp.textContent = fpsTxt;
  }

  let pollTimer = null;
  function schedulePoll(ms) {
    if (pollTimer) clearTimeout(pollTimer);
    pollTimer = setTimeout(pollOnce, ms);
  }

  async function pollOnce() {
    if (paused || !hostVisible || document.hidden || pollInFlight) {
      schedulePoll(300);
      return;
    }
    pollInFlight = true;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 1400);
    try {
      const resp = await fetch('/api/v3/bev25cm?slim=1', { cache: 'no-store', signal: ctrl.signal });
      if (!resp.ok) throw new Error('HTTP ' + resp.status);
      const d = await resp.json();
      if (!d || d.ok === false) throw new Error((d && d.error) ? String(d.error) : 'BEV offline');

      const gRaw = decodeB64(d.grid112x64Base64);
      if (gRaw && gRaw.length === BEV_CELLS) latestGrid = gRaw;
      latestParallax = decodeB64(d.parallaxMaskBase64);
      latestZMask = decodeB64(d.voxelZMask112x64Base64 || d.zMaskBase64 || d.voxelZMaskBase64);
      latestDzM = Number(d.dzM) > 0.05 ? Number(d.dzM) : DZ_M;
      latestSnap = d.bev25cm || {};
      latestS1State = String(d.s1State || '');
      const rawBodyYaw = Number.isFinite(Number(d.egoBodyYawRelRad))
        ? Number(d.egoBodyYawRelRad)
        : (Number.isFinite(Number(latestSnap && latestSnap.egoBodyYawRelRad)) ? Number(latestSnap.egoBodyYawRelRad) : 0.0);
      latestBodyYawRad = Math.max(-Math.PI, Math.min(Math.PI, rawBodyYaw));
      const rawLt = (d.lockedTarget && typeof d.lockedTarget === 'object')
        ? d.lockedTarget
        : ((latestSnap && latestSnap.lockedTarget && typeof latestSnap.lockedTarget === 'object') ? latestSnap.lockedTarget : null);
      latestTarget = (rawLt && rawLt.active) ? rawLt : null;
      const rawPp = (d.plannedPath !== undefined && d.plannedPath !== null)
        ? d.plannedPath
        : ((latestSnap && latestSnap.plannedPath !== undefined && latestSnap.plannedPath !== null) ? latestSnap.plannedPath : null);
      if (Array.isArray(rawPp) && rawPp.length >= 2) {
        latestPlannedPath = { active: true, source: 'fsm', points: rawPp };
      } else if (rawPp && typeof rawPp === 'object' && Array.isArray(rawPp.points) && rawPp.points.length >= 2 && rawPp.active !== false) {
        latestPlannedPath = rawPp;
      } else {
        latestPlannedPath = null;
      }
      meshDirty = true;

      const now = performance.now();
      if (lastPollTs > 0) {
        const instHz = 1000.0 / Math.max(16, now - lastPollTs);
        pollRateEma = pollRateEma > 0 ? (pollRateEma * 0.75 + instHz * 0.25) : instHz;
      }
      lastPollTs = now;
      lastFetchOkTs = now;

      const s = latestSnap;
      const rawPitchDeg = Number.isFinite(Number(s && s.pitchDeg)) ? Number(s.pitchDeg) : 0.0;
      const clampedPitchDeg = Math.max(-65.0, Math.min(15.0, rawPitchDeg));
      followPitchEmaDeg += (clampedPitchDeg - followPitchEmaDeg) * 0.22;
      if (followMode && camPreset === 'follow') applyFollowPitchTarget();

      const isFootMode = Boolean((s && s.isOnFoot) || latestS1State === 'on_foot' || latestS1State === 'in_combat');
      const headingEl = document.getElementById('hudHeading');
      if (headingEl) {
        headingEl.className = 'hud-heading' + (isFootMode ? ' foot' : '');
        const bodyDeg = Math.round(latestBodyYawRad * 180.0 / Math.PI);
        const faceTag = (isFootMode && Math.abs(bodyDeg) >= 15) ? ` · L臉朝 ${bodyDeg >= 0 ? '+' : ''}${bodyDeg}°` : '';
        const modeTag = camPreset === 'follow'
          ? ` · 跟隨P${followPitchEmaDeg >= 0 ? '+' : ''}${Math.round(followPitchEmaDeg)}°`
          : (camPreset === 'iso45' ? ' · 等角 45°' : (camPreset === 'top2d' ? ' · 2D 鳥瞰' : ' · 手動視角'));
        headingEl.textContent = isFootMode
          ? `🚶 ▲ 鏡頭前方 · 步行${faceTag}${modeTag}`
          : `🚗 ▲ 鏡頭前方 · 車頭${modeTag}`;
      }
      const targetEl = document.getElementById('hudTarget');
      if (targetEl) {
        if (latestTarget && latestTarget.active) {
          const knd = String(latestTarget.kind || 'waypoint').toLowerCase();
          const icon = knd === 'car' ? '🚗' : (knd === 'paynspray' ? '🔧' : '📍');
          const lbl = String(latestTarget.label || (knd === 'car' ? '目標車輛' : (knd === 'paynspray' ? "Pay 'n' Spray" : 'GPS 路線')));
          const distM = Math.hypot(Number(latestTarget.fwdM) || 0, Number(latestTarget.latM) || 0);
          targetEl.style.display = 'inline-block';
          targetEl.className = 'hud-target' + (knd === 'waypoint' ? ' kind-waypoint' : (knd === 'paynspray' ? ' kind-paynspray' : ''));
          targetEl.textContent = `${icon} ${lbl} · ${distM.toFixed(1)}m`;
        } else {
          targetEl.style.display = 'none';
        }
      }

      const cellTotal = Number(s.staticCells || 0) + Number(s.roadCells || 0) + Number(s.dynCells || 0) + Number(s.overheadCells || 0) + Number(s.waterCells || 0);
      let anyGridCell = cellTotal > 0;
      if (!anyGridCell && gRaw && gRaw.length === BEV_CELLS) {
        for (let i = 0; i < BEV_CELLS; i++) {
          if (gRaw[i] !== 0) { anyGridCell = true; break; }
        }
      }
      latestHasCells = Boolean(gRaw && gRaw.length === BEV_CELLS && anyGridCell);
      const active = Boolean(s.bev3dVoxelActive || latestHasCells);

      // Show compact idle perception button in topbar/ctrlbar ONLY when perception is idle (authoritative via /api/lite when available!)
      const percRunningNow = (typeof livePerceptionRunning === 'boolean') ? livePerceptionRunning : active;
      const showIdleCta = !percRunningNow;
      const ctrlPerc = document.getElementById('btnCtrlPerc');
      const mobPerc = document.getElementById('bevMobPercBtn');
      if (ctrlPerc) {
        ctrlPerc.classList.toggle('hidden', !showIdleCta);
        if (percRunningNow) ctrlPerc.disabled = false;
      }
      if (mobPerc) {
        mobPerc.classList.toggle('hidden', !showIdleCta);
        if (percRunningNow) { mobPerc.disabled = false; mobPerc.textContent = '開啟感知'; }
      }
      const mobDot = document.getElementById('bevMobDot');
      if (mobDot && liveConnected === null) mobDot.className = 'bm-dot ' + (active ? 'live' : 'idle');

      // Live SharpDepthM4_V2 & FlashOccM4 V4 telemetry
      const depthEng = String(s.activeDepthEngine || (s.sharpDepthV2Active ? 'V2_SHARP' : 'DAV2'));
      if (!sharpV2Toggling) {
        sharpV2EnabledState = depthEng.toUpperCase().includes('SHARP');
        syncSharpButton(depthEng);
      }
      const mobEng = document.getElementById('bevMobEng');
      if (mobEng) {
        const isV2 = depthEng.toUpperCase().includes('SHARP');
        mobEng.textContent = (isV2 ? 'V2' : 'DAV2') + (s.flashOccActive !== false ? '+V4' : '');
      }
      const gpuMs = Number(s.bevGpuMs);
      const foOn = Boolean(s.flashOccActive);
      const aneMs = Number(s.flashOccAneMs);
      const shMs = Number(s.sharpDepthV2Ms);
      const shHz = Number(s.sharpDepthV2Hz);
      const shValid = Number(s.sharpDepthV2ValidRatio);
      const shCeil = Number(s.sharpDepthV2CeilingSuppressed || 0);
      const s1 = String(d.s1State || 'live');
      const hasLiveZm = Boolean(latestZMask && latestZMask.length === BEV_CELLS);

      setStatusPills(
        active ? 'live' : 'idle',
        active ? `🟢 ACTIVE · ${s1}` : `🟡 IDLE · ${s1}`,
        `⚡ ${depthEng}`,
        `GPU ${Number.isFinite(gpuMs) ? gpuMs.toFixed(2) : '--'} ms`,
        foOn ? `V4 ${Number.isFinite(aneMs) ? aneMs.toFixed(2) : '--'} ms` : 'V4 OFF',
        `${pollRateEma.toFixed(1)} Hz`
      );
      document.getElementById('hudVer').textContent =
        `BEV ${String(s.bevSubVersion || d.bevSubVersion || '3.8x')} | ${depthEng} | zMask ${hasLiveZm ? '8b LIVE' : 'est'}`;
      document.getElementById('hudSharp').textContent =
        `SharpDepth V2: ${Number.isFinite(shMs) && shMs > 0 ? shMs.toFixed(1) : '--'}ms · ${Number.isFinite(shHz) ? shHz.toFixed(0) : '0'}Hz · valid ${Number.isFinite(shValid) ? Math.round(shValid * 100) : 0}% · ceil抑制 ${shCeil}`;
      document.getElementById('hudFlashOcc').textContent =
        `FlashOcc V4: ${foOn && Number.isFinite(aneMs) ? aneMs.toFixed(2) + 'ms' : 'OFF'} · cars ${Number(s.flashOccCarCells || 0)} · stripes ${Number(s.flashOccStripeCells || 0)} · poles ${Number(s.flashOccPoleCells || 0)}`;
      document.getElementById('hudCounts').textContent =
        `Static ${Number(s.staticCells || 0)} | Road ${Number(s.roadCells || 0)} | Dyn ${Number(s.dynCells || 0)} | Ov ${Number(s.overheadCells || 0)} | Par ${Number(s.parallaxCells || 0)}`;
      document.getElementById('hudClear').textContent =
        `Fwd ${Number(s.bestFwdClearM || 0).toFixed(1)}m | L ${Number(s.leftClearM || 0).toFixed(1)}m | R ${Number(s.rightClearM || 0).toFixed(1)}m | Rev ${Number(s.bestRevClearM || 0).toFixed(1)}m`;

      schedulePoll(85);
    } catch (err) {
      const staleSec = lastFetchOkTs > 0 ? ((performance.now() - lastFetchOkTs) / 1000).toFixed(0) : null;
      setStatusPills(
        'err',
        staleSec ? `🔴 離線 (${staleSec}s)` : '⚪ 等待 :8766 BEV...',
        '⚡ --',
        'GPU -- ms',
        'V4 --',
        '0.0 Hz'
      );
      const ctrlPerc = document.getElementById('btnCtrlPerc');
      if (ctrlPerc) ctrlPerc.classList.add('hidden');
      const mobDot = document.getElementById('bevMobDot');
      if (mobDot) mobDot.className = 'bm-dot';
      schedulePoll(550);
    } finally {
      clearTimeout(timer);
      pollInFlight = false;
    }
  }

  // Standalone (/bev3d non-embed) Lite Status Sync + Mobile Zero-Leak Stream/Depth/Seg Pollers
  let livePerceptionRunning = null;
  let liveConnected = null;
  function isBevMobStandalone() {
    return !isEmbed && !isClean && window.innerWidth <= 820;
  }
  const bmBusy = {};
  async function pollBevMobCanvas(canvasId, url, intervalMs) {
    const scheduleNext = (ms) => setTimeout(() => pollBevMobCanvas(canvasId, url, intervalMs), ms);
    if (document.hidden || !isBevMobStandalone() || bmBusy[canvasId]) {
      scheduleNext(500);
      return;
    }
    bmBusy[canvasId] = true;
    const t0 = performance.now();
    let bmp = null;
    try {
      const r = await fetch(url, { cache: 'no-store' });
      if (r.ok && r.status === 200) {
        const blob = await r.blob();
        if (blob.size > 64) {
          bmp = await createImageBitmap(blob);
          const cv = document.getElementById(canvasId);
          if (cv) {
            if (cv.width !== bmp.width || cv.height !== bmp.height) {
              cv.width = bmp.width; cv.height = bmp.height;
            }
            cv.getContext('2d').drawImage(bmp, 0, 0);
          }
        }
      }
    } catch (_) {
    } finally {
      if (bmp) { try { bmp.close(); } catch (_) {} }
      bmBusy[canvasId] = false;
      const dt = performance.now() - t0;
      scheduleNext(Math.max(40, intervalMs - dt));
    }
  }
  async function pollBevMobLite() {
    if (!document.hidden && !isEmbed && !isClean) {
      try {
        const r = await fetch('/api/lite', { cache: 'no-store' });
        if (r.ok) {
          const j = await r.json();
          liveConnected = Boolean(j.connected);
          if (typeof j.perceptionRunning === 'boolean') livePerceptionRunning = j.perceptionRunning;
          const fp = document.getElementById('bevMobFps');
          if (fp) fp.textContent = `${j.videoFPS || 0} FPS`;
          const dot = document.getElementById('bevMobDot');
          if (dot) dot.className = 'bm-dot' + (j.connected ? ' live' : (j.connecting ? ' idle' : ''));
          const showIdle = (typeof j.perceptionRunning === 'boolean') ? !j.perceptionRunning : false;
          const pb = document.getElementById('bevMobPercBtn');
          if (pb) {
            pb.classList.toggle('hidden', !showIdle);
            if (!showIdle) { pb.disabled = false; pb.textContent = '開啟感知'; }
          }
          const cb = document.getElementById('btnCtrlPerc');
          if (cb) {
            cb.classList.toggle('hidden', !showIdle);
            if (!showIdle) cb.disabled = false;
          }
        }
      } catch (_) {}
    }
    setTimeout(pollBevMobLite, 1000);
  }
  if (!isEmbed && !isClean) {
    pollBevMobCanvas('bevMobStreamCv', '/api/frame.jpg', 85);
    pollBevMobCanvas('bevMobDepthCv', '/api/v3/depth.jpg', 130);
    pollBevMobCanvas('bevMobSegCv', '/api/v3/semseg.jpg', 130);
    pollBevMobLite();
  }

  requestAnimationFrame(renderFrame);
  schedulePoll(30);
})();
</script>
</body>
</html>"""


HFSM_FLOW_HTML = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>偷車賣車即時狀態機流程圖（35 節點 Deep HFSM · 4 步契約）</title>
  <style>
    :root {
      --bg: #070b14;
      --card: #0e1726;
      --card-hi: #132036;
      --border: #1e293b;
      --card-border: #1e3a5f;
      --fg: #e2e8f0;
      --muted: #94a3b8;
      --primary: #22d3ee;
      --primary-fg: #031522;
      --success: #22c55e;
      --error: #f87171;
      --warning: #fbbf24;
      --orange: #fb923c;
      --chart2: #38bdf8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 14px 18px 24px;
      background: var(--bg);
      color: var(--fg);
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang TC", "Noto Sans TC", sans-serif;
      -webkit-font-smoothing: antialiased;
    }
    .wrap { max-width: 1340px; margin: 0 auto; display: flex; flex-direction: column; gap: 10px; }
    .topbar {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 10px; padding-bottom: 10px; border-bottom: 1px solid var(--border);
    }
    .title-block h1 { margin: 0; font-size: 17px; font-weight: 800; letter-spacing: -0.01em; }
    .title-block p { margin: 3px 0 0; font-size: 12px; color: var(--muted); }
    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; font-size: 12px; }
    .btn {
      cursor: pointer; border-radius: 7px; padding: 5px 10px; font-size: 12px; font-weight: 700;
      border: 1px solid var(--border); background: var(--card); color: var(--fg);
      text-decoration: none; display: inline-flex; align-items: center; gap: 5px;
      transition: filter 0.14s ease, border-color 0.14s ease;
    }
    .btn:hover { filter: brightness(1.12); }
    .btn.primary { background: var(--primary); color: var(--primary-fg); border-color: var(--primary); }
    .btn.live-on { background: #064e3b; color: #a7f3d0; border-color: #10b981; }
    .btn.warn { border-color: var(--warning); color: var(--warning); }
    .btn.err { border-color: var(--error); color: var(--error); }
    .btn.nav { background: #0c2238; border-color: #0284c7; color: #bae6fd; }
    .live-strip {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
      padding: 8px 12px; border-radius: 9px; background: var(--card); border: 1px solid var(--border);
      font-size: 12px;
    }
    .live-pill {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 3px 9px; border-radius: 999px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-weight: 800; font-size: 11.5px; border: 1px solid var(--border); background: #0a1220;
    }
    .live-pill.ok { border-color: #10b981; color: #6ee7b7; background: #052e22; }
    .live-pill.idle { border-color: #475569; color: #cbd5e1; }
    .live-pill.int { border-color: #ef4444; color: #fecaca; background: #450a0a; }
    .callstack-bar {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
      padding: 6px 12px; border-radius: 8px; background: #0a1222; border: 1px solid #1e3a5f;
      font-size: 11.5px;
    }
    .cs-group { display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }
    .cs-chip {
      cursor: pointer; padding: 2px 7px; border-radius: 5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-weight: 800; font-size: 11px; border: 1px solid #334155; background: #0f1b30; color: #cbd5e1;
    }
    .cs-chip.top { background: #0c354c; border-color: var(--primary); color: #a5f3fc; }
    .cs-ret {
      padding: 2px 7px; border-radius: 5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-weight: 800; font-size: 11px; border: 1px solid #10b981; background: #052e22; color: #6ee7b7;
    }
    .cs-tried {
      cursor: pointer; padding: 2px 6px; border-radius: 5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-weight: 700; font-size: 10.5px; border: 1px dashed rgba(251,146,60,0.65); background: rgba(251,146,60,0.12);
      color: #fdba74; text-decoration: line-through;
    }
    .loop-banner {
      display: none; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
      padding: 8px 12px; border-radius: 8px; background: linear-gradient(90deg, #450a0a, #7f1d1d);
      border: 1.5px solid #ef4444; color: #fee2e2; font-size: 12px; font-weight: 800;
      box-shadow: 0 0 14px rgba(239,68,68,0.35);
    }
    .loop-banner.show { display: flex; }
    .stepper { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 6px; font-size: 12px; }
    .step-cell {
      padding: 6px 8px; border-radius: 7px; border: 1px solid var(--border);
      background: var(--card); color: var(--muted); text-align: center;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-weight: 700;
    }
    .step-cell.cur { background: var(--primary); color: var(--primary-fg); border-color: var(--primary); font-weight: 900; }
    .step-cell.done { color: var(--success); border-color: var(--success); background: #072215; }
    .int-bar {
      display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
      padding: 6px 10px; border-radius: 8px; background: #101522; border: 1px solid var(--border); font-size: 11.5px;
    }
    .int-chip {
      cursor: pointer; padding: 3px 8px; border-radius: 6px; border: 1px solid #334155;
      background: #0b1120; color: #cbd5e1; font-weight: 700; font-size: 11px;
    }
    .int-chip.active { background: #7f1d1d; border-color: #ef4444; color: #fff; box-shadow: 0 0 10px rgba(239,68,68,0.5); }
    .int-chip.sel { border-color: var(--warning); color: var(--warning); }
    .graph-card {
      border-radius: 10px; background: var(--card); border: 1px solid var(--border);
      padding: 10px 12px; display: flex; flex-direction: column; gap: 8px;
    }
    .legend { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; font-size: 11.5px; }
    .legend-items { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; color: var(--muted); }
    .lg-item { display: inline-flex; align-items: center; gap: 5px; }
    .svg-wrap { width: 100%; overflow-x: auto; }
    svg#flow-svg { width: 100%; min-width: 960px; height: auto; display: block; user-select: none; }
    .node-g { cursor: pointer; transition: opacity 0.14s ease; }
    .node-g:hover rect.box { filter: brightness(1.14); }
    .edge-path { transition: opacity 0.18s ease, stroke-width 0.18s ease; }
    @keyframes pulseRing {
      0%, 100% { stroke-opacity: 1; }
      50% { stroke-opacity: 0.35; }
    }
    .active-pulse { animation: pulseRing 1.3s ease-in-out infinite; }
    .bottom-grid { display: grid; grid-template-columns: 1.45fr 1fr 1fr; gap: 10px; }
    @media (max-width: 1080px) { .bottom-grid { grid-template-columns: 1fr; } .stepper { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
    .inspector {
      border-radius: 10px; background: var(--card); border: 1px solid rgba(34,211,238,0.5);
      padding: 12px 14px; display: flex; flex-direction: column; gap: 10px;
    }
    .ins-head {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 8px; padding-bottom: 8px; border-bottom: 1px solid var(--card-border);
    }
    .code-badge {
      padding: 2px 8px; border-radius: 5px; background: var(--primary); color: var(--primary-fg);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 900; font-size: 12px;
    }
    .steps-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 12px; }
    @media (max-width: 680px) { .steps-grid { grid-template-columns: 1fr; } }
    .step-box {
      padding: 9px 10px; border-radius: 7px; background: var(--bg); border: 1px solid var(--border);
      line-height: 1.5;
    }
    .step-box .st-title { font-weight: 800; margin-bottom: 4px; font-size: 11.5px; }
    .hotspot-card, .trace-card {
      border-radius: 10px; background: var(--card); border: 1px solid var(--border);
      padding: 12px 14px; display: flex; flex-direction: column; gap: 8px;
    }
    .hotspot-card { border-color: rgba(251,146,60,0.42); }
    .trace-head {
      display: flex; align-items: center; justify-content: space-between;
      padding-bottom: 7px; border-bottom: 1px solid var(--card-border); font-size: 12px; font-weight: 800;
    }
    .hotspot-list, .trace-list { display: flex; flex-direction: column; gap: 6px; max-height: 245px; overflow-y: auto; padding-right: 4px; }
    .hs-row {
      cursor: pointer; padding: 6px 8px; border-radius: 6px; background: var(--bg); border: 1px solid var(--border);
      display: flex; flex-direction: column; gap: 4px; font-size: 11.2px;
    }
    .hs-row:hover { border-color: var(--orange); }
    .hs-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
    .hs-bar-bg { height: 4px; border-radius: 99px; background: #1e293b; overflow: hidden; }
    .hs-bar-fill { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #38bdf8, #fb923c); }
    .hs-edges { display: flex; flex-wrap: wrap; gap: 5px; padding-top: 4px; border-top: 1px dashed #1e293b; }
    .hs-edge-pill {
      padding: 2px 6px; border-radius: 5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 10.5px; font-weight: 800; border: 1px solid rgba(248,113,113,0.45);
      background: rgba(127,29,29,0.28); color: #fca5a5;
    }
    .trace-item {
      padding: 7px 9px; border-radius: 6px; background: var(--bg); border: 1px solid var(--border);
      font-size: 11.5px; line-height: 1.35;
    }
    .trace-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 2px; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    .tr-tag { padding: 1px 6px; border-radius: 4px; font-size: 10.5px; font-weight: 800; border: 1px solid; }
    .walk-btn {
      cursor: pointer; padding: 3px 8px; border-radius: 5px; font-size: 11px; font-weight: 700; border: 1px solid;
      background: transparent;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="topbar">
      <div class="title-block">
        <h1>🧭 偷車賣車即時狀態機流程圖（35 節點 Deep HFSM · 5c-0..5c-6 脫困分支）</h1>
        <p>固定 4 步：<strong>① 偵測現況（ML→GPU）→ ② 異常退路（Retreat）→ ③ 輸出動作（CPU）→ ④ 前進檢測（Advance）</strong>。對著 PS5 螢幕即時看 Call Stack、脫困換招、迴圈警示與熱點剖析。</p>
      </div>
      <div class="controls">
        <button id="btn-live-toggle" class="btn live-on" onclick="toggleLiveMode()">📡 即時 PS5：ON (250ms)</button>
        <button class="btn" id="btn-follow-live" onclick="resumeFollowLive()" style="display:none;border-color:#22d3ee;color:#67e8f9;">🎯 切回跟隨即時狀態</button>
        <button class="btn" onclick="startScenario('happy')">▶ 演示：完整賣車</button>
        <button class="btn err" onclick="startScenario('lockfail')">▶ 演示：勾鎖失敗回1</button>
        <button class="btn warn" onclick="startScenario('fence')">▶ 演示：5c 脫困換招</button>
        <a class="btn nav" href="/">🎮 返回主控台</a>
        <a class="btn nav" href="/bev3d">🧊 BEV 3D</a>
        <a class="btn nav" href="/scoreboard">🏆 計分板</a>
      </div>
    </div>

    <div class="live-strip">
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;">
        <span id="live-conn-pill" class="live-pill idle">⚪ 連線 /api/v3/fsm/status 中...</span>
        <span id="live-hfsm-pill" class="live-pill idle">尚無即時 HFSM 狀態</span>
        <span id="live-reason-text" style="color:#94a3b8;font-size:11.5px;"></span>
      </div>
      <div class="mono" style="font-size:11px;color:#94a3b8;">
        <span id="live-stack-text">SF: -</span> · <span id="live-tag-text">tag: -</span>
      </div>
    </div>

    <div class="callstack-bar" id="callstack-bar">
      <div class="cs-group">
        <span style="color:var(--primary);font-weight:800;">📚 Call Stack:</span>
        <div id="cs-chips" class="cs-group"></div>
        <span id="cs-return" class="cs-ret" style="display:none;"></span>
        <span id="cs-depth" class="mono" style="color:var(--muted);font-size:10.5px;"></span>
      </div>
      <div class="cs-group" id="cs-tried-wrap" style="display:none;">
        <span style="color:var(--orange);font-weight:800;">⊘ 已試脫困:</span>
        <div id="cs-tried-chips" class="cs-group"></div>
      </div>
    </div>

    <div class="loop-banner" id="loop-alert-banner">
      <span id="loop-alert-text">🔴 LOOP_ALERT 偵測到反覆震盪迴圈</span>
      <span id="loop-alert-meta" class="mono" style="font-size:11.5px;color:#fecaca;"></span>
    </div>

    <div class="stepper" id="stage-stepper"></div>

    <div class="int-bar">
      <span style="color:var(--warning);font-weight:800;">⚡ 全域中斷 (phase 0):</span>
      <div id="int-chips" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
      <span style="margin-left:auto;color:var(--muted);font-size:11px;">權限：<b class="mono" style="color:var(--fg);">CPU 決定 &gt; GPU 修飾 &gt; ML 提供狀態</b></span>
    </div>

    <div class="graph-card">
      <div class="legend">
        <div class="legend-items">
          <span class="lg-item"><span style="width:16px;height:2px;background:var(--success);display:inline-block;"></span>前進（Advance）</span>
          <span class="lg-item"><span style="width:16px;height:0;border-top:2px dashed var(--error);display:inline-block;"></span>退回（Retreat）</span>
          <span class="lg-item"><span style="width:12px;height:12px;border-radius:3px;border:2px solid var(--primary);display:inline-block;"></span>執行中 ●</span>
          <span class="lg-item"><span style="width:12px;height:12px;border-radius:3px;background:rgba(34,197,94,0.28);border:1.5px solid var(--success);display:inline-block;"></span>已完成 ✓</span>
          <span class="lg-item"><span style="width:12px;height:12px;border-radius:3px;background:rgba(251,146,60,0.16);border:1.5px dashed var(--orange);display:inline-block;"></span>已試失敗 ⊘</span>
        </div>
        <div id="mode-hint" style="font-size:11.5px;color:var(--primary);font-weight:700;">📡 LIVE 250ms 自動輪詢 PS5 即時狀態</div>
      </div>
      <div class="svg-wrap">
        <svg id="flow-svg" viewBox="0 0 1200 476"></svg>
      </div>
    </div>

    <div class="bottom-grid">
      <div class="inspector">
        <div class="ins-head">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span id="ins-code" class="code-badge">1b</span>
            <strong id="ins-name" style="font-size:14px;"></strong>
            <span id="ins-stage" style="font-size:12px;color:var(--muted);"></span>
          </div>
          <div id="ins-walk-btns" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
        </div>
        <div class="steps-grid">
          <div class="step-box" style="border-color:rgba(56,189,248,0.45);">
            <div class="st-title" style="color:var(--chart2);">① 偵測現在的狀態（ML → GPU 修飾）</div>
            <div id="s-detect"></div>
          </div>
          <div class="step-box" style="border-color:rgba(248,113,113,0.45);">
            <div class="st-title" style="color:var(--error);">② 有問題往哪退回（Retreat）</div>
            <div id="s-retreat"></div>
          </div>
          <div class="step-box" style="border-color:rgba(34,211,238,0.45);">
            <div class="st-title" style="color:var(--primary);">③ 動作輸出（CPU 決定）</div>
            <div id="s-emit"></div>
          </div>
          <div class="step-box" style="border-color:rgba(34,197,94,0.45);">
            <div class="st-title" style="color:var(--success);">④ 偵測前進 → 往下走（Advance）</div>
            <div id="s-advance"></div>
          </div>
        </div>
      </div>

      <div class="hotspot-card" id="hotspot-card">
        <div class="trace-head">
          <span style="color:var(--orange);">🔥 熱點除錯面板 (Hotspots)</span>
          <span id="hotspot-ticks" class="mono" style="color:var(--muted);font-weight:700;">0 ticks</span>
        </div>
        <div id="hotspot-list" class="hotspot-list"></div>
      </div>

      <div class="trace-card">
        <div class="trace-head">
          <span>📜 逐步切換紀錄（64 步環形）</span>
          <span id="trace-count" class="mono" style="color:var(--muted);font-weight:700;">0 步</span>
        </div>
        <div id="trace-list" class="trace-list"></div>
      </div>
    </div>
  </div>

  <script>
    const STAGE_META = [
      { p: 1, title: "1. 找車", col: 0, x: 16, w: 150 },
      { p: 2, title: "2. 貼近車門", col: 1, x: 190, w: 150 },
      { p: 3, title: "3. 搶車/勾鎖 🔒", col: 2, x: 364, w: 150 },
      { p: 4, title: "4. 開圖設點", col: 3, x: 538, w: 150 },
      { p: 5, title: "5. 敢開赴店", col: 4, x: 712, w: 278 },
      { p: 6, title: "6. 噴漆賣車", col: 5, x: 1014, w: 168 }
    ];

    const STUCK_PLAYBOOKS = ["5c-1", "5c-2", "5c-3", "5c-4", "5c-5", "5c-6"];

    const INT_NODES = {
      "INT-1": { p: 0, name: "落水逃生", short: "swim_to_shore / 棄淹車",
        detect: "GPU physInWater=true（經 dryLandNotWater OR 嚴格防誤判，僅真海洋/水域觸發）。",
        retreat: "車已淹毀 → 立即按 △ 棄車浮出水面。",
        emit: "朝向小地圖陸地最高信心方向游回岸邊並登岸。",
        advance: "上岸後 physInWater=false → 回到 1b 重新找車。",
        adv: [{ to: "1b", why: "登岸重找車" }], ret: [] },
      "INT-2": { p: 0, name: "警追/投降即逃", short: "evade_police_sf",
        detect: "OCR 偵測通緝/投降/拘捕警告或警笛音訊事件。",
        retreat: "若在地面被逼近 → 急跑遠離警員回到 1b。",
        emit: "車內全油門沿開闊幹道拉開甩警，不原地停車投降。",
        advance: "脫離警追安全 → 依所在位置恢復 5a 赴店或 1b 找車。",
        adv: [{ to: "5a", why: "車內續赴店" }, { to: "1b", why: "步行重找" }], ret: [] },
      "INT-3": { p: 0, name: "扭打 □ 掙脫", short: "qte_mash_square",
        detect: "in_combat 或 OCR 出現「連按 □ 掙脫」/ NPC 拖人。",
        retreat: "落回地面且敵人在旁 → 跑離退回 1b 找別台車。",
        emit: "8.7 Hz 穩定連按 □ 掙脫（含 K5 冷卻保護）。",
        advance: "掙脫並坐穩車內 → 立即切入 4a 開離原車主。",
        adv: [{ to: "4a", why: "坐穩衝離" }, { to: "1b", why: "脫離重找" }], ret: [] },
      "INT-4": { p: 0, name: "硬底線防卡自癒", short: "系統/存檔頁保護",
        detect: "偵測誤開手機/儲存遊戲/載入畫面（鐵律 #3 嚴守禁存）或 K2/K5 硬底線保護。",
        retreat: "無（立即退出異常畫面並恢復可控實機）。",
        emit: "按 ○ 退出非目標系統頁，絕不觸碰任何存檔列，觸發自癒回位。",
        advance: "回到實機畫面 → 依入座狀態切回 5a 或 1b。",
        adv: [{ to: "5a", why: "車內續開" }, { to: "1b", why: "步行續找" }], ret: [] }
    };

    const NODES = {
      "1a": { p: 1, row: 0, name: "喚回記憶車", short: "查 5 格路過記憶",
        detect: "GPU 確認 physSeatedInCar=false；檢查 60s 內路過的可賣車記憶（航位推算相對位置）。",
        retreat: "記憶為空、超距或視野內車已消失 → 退至 1b 環視掃描。",
        emit: "若背後有記憶車，原地轉身 180° 對準該車方向。",
        advance: "視野重新抓到該記憶車且可達 → 前進 2a 視角對準。",
        adv: [{ to: "2a", why: "找到記憶車" }], ret: [{ to: "1b", why: "無記憶車" }] },
      "1b": { p: 1, row: 1, name: "環視掃描", short: "水平轉 R 找車",
        detect: "ML 車輛框＋GPU 水平修正（不仰天、不看地）；過濾紅 SUV、聯結車與 30s 黑名單。",
        retreat: "轉滿一圈仍無可賣車 → 轉 1d 沿路換區探索。",
        emit: "平穩水平轉動 R 搖桿掃描周圍車流與停車格（禁亂跳 □）。",
        advance: "視野出現 ≥1 台候選車 → 前進 1c 確認可賣與擇優。",
        adv: [{ to: "1c", why: "掃到候選車" }], ret: [{ to: "1d", why: "周圍無車" }] },
      "1c": { p: 1, row: 2, name: "候選確認擇優", short: "驗車型·挑最優",
        detect: "比對候選車型（排除貨車/摩托/自有紅SUV）、距離與 BEV 通道是否被圍牆隔死。",
        retreat: "候選車全不可達或已被黑名單 → 退至 1d 換區探索。",
        emit: "鎖定最近且通道暢通的目標車 3D 世界座標。",
        advance: "目標鎖定完成 → 前進 2a 視角對準目標車。",
        adv: [{ to: "2a", why: "鎖定最佳車" }], ret: [{ to: "1d", why: "皆不可達" }] },
      "1d": { p: 1, row: 3, name: "沿路換區探索", short: "跑往開闊路口",
        detect: "GPU physMoving 驗證有前進；監控是否被柱子卡住 0.7s；第 1 幀看到真轎車立刻打斷！",
        retreat: "跑到定點仍沒車 → 退回 1b 再次環視掃描。",
        emit: "鎖定前方開闊馬路定點跑步前進；遇柱 0.7s 橫移繞過。",
        advance: "第 1 幀看到可賣車立刻打斷探索 → 前進 1c 確認擇優。",
        adv: [{ to: "1c", why: "發現真車打斷" }], ret: [{ to: "1b", why: "到點再環視" }] },

      "2a": { p: 2, row: 0, name: "視角對準車", short: "調鏡頭看目標",
        detect: "目標車 2D 中心 cx 是否偏離中央（|cx-0.5|>0.22）；BEV 鎖定相對座標防樹枝遮擋。",
        retreat: "目標車開走或完全丟失 → 退回 1b 重新環視找車。",
        emit: "調整 R 搖桿把目標車拉回畫面中央，並開始朝車邁步。",
        advance: "目標穩定落在中央視野 → 前進 2b 邊走邊測距逼近。",
        adv: [{ to: "2b", why: "鏡頭對準" }], ret: [{ to: "1b", why: "目標消失" }] },
      "2b": { p: 2, row: 1, name: "測距逼近不遠離", short: "3訊號閉環逼近",
        detect: "每 0.5s 檢查 3 訊號：BEV 距離縮小 / 車框放大 / 深度變近；監控小地圖真實位移。",
        retreat: "3s 沒靠近切繞路；5.5s 仍無法靠近或判定紅 SUV → 黑名單 15s 退回 1b。",
        emit: "直奔目標車（不遠離），卡柱 0.7s 自動橫移繞過。",
        advance: "距離 ≤2.2m 或畫面亮起門鎖提示 → 前進 2c 貼門轉身。",
        adv: [{ to: "2c", why: "≤2.2m 到位" }], ret: [{ to: "1b", why: "5.5s走不到" }] },
      "2c": { p: 2, row: 2, name: "轉身貼門到位", short: "面向門準備按△",
        detect: "確認距離 ≤2.2m 或 qteCls=1（門鎖提示）且非巨型聯結車／自有紅 SUV。",
        retreat: "車開走或接近後發現為拒收車型 → 黑名單退回 1b。",
        emit: "面向車門站定並保證移交 3a 至少送出 1 次真 △（不因 0.2s 閃爍跳過）。",
        advance: "貼門條件滿足 → 前進 3a 按 △ 觸發上車。",
        adv: [{ to: "3a", why: "貼門就緒" }], ret: [{ to: "1b", why: "目標失效" }] },

      "3a": { p: 3, row: 0, name: "按 △ 觸發上車", short: "分流：搶車/勾鎖",
        detect: "按 △ 後偵測實機回饋：直接開門 / 亮 (R) 鎖環 (qteCls=1,2) / 遭車主拉人扭打 (□)。",
        retreat: "完全無互動反應或異常卡住 → 退入 3f 強制清理回 1b。",
        emit: "送出 △ 上車鍵，並依遊戲回饋鎖進唯一對應分支。",
        advance: "沒鎖/拉駕駛 → 3b；上鎖出環 → 3c；遭反抗扭打 → 3e。",
        adv: [{ to: "3b", why: "開門/搶車" }, { to: "3c", why: "上鎖出(R)環" }, { to: "3e", why: "車主反抗□" }],
        ret: [{ to: "3f", why: "按△無反應" }] },
      "3b": { p: 3, row: 1, name: "搶車／進艙入座", short: "確認 GPU 入座",
        detect: "GPU physSeatedInCar（含 egoCarCoverage≥0.30 與防閃爍遲滯）與 physEngineActive。",
        retreat: "遭車主拉出扭打 → 轉 3e □ QTE；始終未入座 → 3f 清理回 1b。",
        emit: "等待坐穩駕駛座（不盲目亂轉 R 鏡頭）。",
        advance: "已入座且引擎著 → 前進 4a 開離現場；入座但死引擎 → 轉 3d 點火。",
        adv: [{ to: "4a", why: "入座可開" }, { to: "3d", why: "死引擎補點火" }],
        ret: [{ to: "3e", why: "被拉出扭打" }, { to: "3f", why: "未入座失敗" }] },
      "3c": { p: 3, row: 2, name: "硬鎖勾車鎖 🔒", short: "v231b 跑滿(R)環",
        detect: "qteCls=1/2 或 (R) 環亮起即硬鎖；GPU 監控鏡頭防狂轉（≥0.65s 才中止）。",
        retreat: "完整週期逾時／失敗或真鏡頭狂轉 → 唯一退路 3f（強制回 1b，禁回 2）。",
        emit: "等環 ≥2.6s，以小步幅（120°/s 粗掃 → 32°/s 精調）鎖住峰值填滿圓環。",
        advance: "圓環填滿開鎖進車 → 前進 3b 確認入座。",
        adv: [{ to: "3b", why: "解鎖開門" }], ret: [{ to: "3f", why: "勾鎖失敗" }] },
      "3d": { p: 3, row: 3, name: "艙內 (R) 點火", short: "破窗後掃點火環",
        detect: "GPU physSeatedInCar=true 且 physEngineActive=false；豁免 -39° 俯視點火鏡頭誤判。",
        retreat: "點火逾時 2 次仍無反應 → 3f / △ 棄車回 1b。",
        emit: "執行 (R) 點火環掃描與鎖定峰值發動引擎。",
        advance: "點火環完成／引擎著 → 前進 4a 開離現場。",
        adv: [{ to: "4a", why: "引擎發動" }], ret: [{ to: "3f", why: "點火失敗" }] },
      "3e": { p: 3, row: 4, name: "搶車 □ QTE 掙脫", short: "8.7Hz 連按 □",
        detect: "偵測 in_combat 或 OCR「連按 □ 掙脫」；GPU 判斷人在車內或車外。",
        retreat: "掙脫後已落回地面且敵人在旁 → 逃離拉開退回 1b 找別台車。",
        emit: "以 8.7 Hz 節奏連按 □ 掙脫（含 K5 冷卻保護），不戀戰。",
        advance: "掙脫成功且已入座 → 立刻前進 4a 踩油門衝離原車主。",
        adv: [{ to: "4a", why: "掙脫並坐穩" }], ret: [{ to: "1b", why: "下車逃離重找" }] },
      "3f": { p: 3, row: 5, name: "失敗清理 → 回 1", short: "○取消+黑名單30s",
        detect: "檢查 qteCls=1/2 是否仍卡在鎖具畫面；記錄失敗車座標。",
        retreat: "無（本節點即為 Stage 3 唯一強制退回通道）。",
        emit: "按 ○ 取消鎖具（僅開鎖後）→ 黑名單 30s → 拉開走遠 1.2s。",
        advance: "清理完畢 → 強制回到 1b 環視找新車（絕不停留在 2 貼門）。",
        adv: [{ to: "1b", why: "強制回找新車" }], ret: [] },

      "4a": { p: 4, row: 0, name: "開離原車主", short: "r2=0.42~0.65衝離",
        detect: "GPU physSeatedInCar=true、physMoving、physBestOpenSteer。",
        retreat: "死引擎原地不動 → 退 3d 點火；遭拉下車 → 退 1b。",
        emit: "pos:bold_steal_getaway 果斷踩油門拉開現場 1–2 秒。",
        advance: "已拉開安全車距 → 前進 4b 開暫停選單。",
        adv: [{ to: "4b", why: "脫離原車主" }], ret: [{ to: "3d", why: "死引擎" }, { to: "1b", why: "被拖下車" }] },
      "4b": { p: 4, row: 1, name: "開暫停選單→地圖", short: "OPTIONS→第0列✕",
        detect: "s1=menu、OCR 確認頂列「地圖」；硬守鐵律 #3 禁入「儲存遊戲/載入遊戲」。",
        retreat: "誤入儲存/載入頁或開到手機 → 按 ○ 退出退回 4a/4b 重試。",
        emit: "等 0.36s 確認選中「地圖」後按 ✕ 進地圖頁。",
        advance: "畫面切為地圖（s1=map）→ 前進 4c 讀車卡驗可賣。",
        adv: [{ to: "4c", why: "進入地圖頁" }], ret: [{ to: "4a", why: "誤選單退出" }] },
      "4c": { p: 4, row: 2, name: "讀車卡驗可賣", short: "鐵律 #1 確認售價",
        detect: "讀取地圖右上角車輛資訊卡 OCR（出售價值 $X / 有興趣 vs 沒有興趣）。",
        retreat: "OCR 顯示「沒有興趣」或不可賣警車/商業車 → 關圖 △ 棄車退回 1b。",
        emit: "標記 liveConfirmedSellableCar = true，防重複開圖。",
        advance: "確認為可賣車 → 前進 4d 移動游標鎖噴漆店。",
        adv: [{ to: "4d", why: "確認可賣" }], ret: [{ to: "1b", why: "拒收棄車" }] },
      "4d": { p: 4, row: 3, name: "游標鎖噴漆店設點", short: "找最近噴漆店按✕",
        detect: "展開左側清單比對高亮列 OCR「給點顏色噴漆店」與目的地設點狀態。",
        retreat: "清單錯位或誤退回暫停選單 → 退回 4b 重新進地圖。",
        emit: "移動游標至最近噴漆店並按 ✕ 設下藍線 GPS 導航。",
        advance: "偵測到「移除目的地 ✕」或距離顯示 → 前進 4e 關閉地圖。",
        adv: [{ to: "4e", why: "GPS 設點完成" }], ret: [{ to: "4b", why: "選單錯位" }] },
      "4e": { p: 4, row: 4, name: "關圖回到駕駛", short: "收地圖驗證藍線",
        detect: "s1 回歸 in_vehicle、GPU 過場 0.45s 保護。",
        retreat: "退回後發現人已在車外 → 退回 1b 找車。",
        emit: "按 OPTIONS/○ 乾淨關閉地圖回到實機畫面。",
        advance: "GPU physSeatedInCar=true → 正式前進 5a 馬路巡航。",
        adv: [{ to: "5a", why: "上路跟導航" }], ret: [{ to: "1b", why: "已不在車內" }] },

      "5a": { p: 5, row: 0, name: "馬路巡航(連續控制)", short: "0.34~0.68 敢開繞車",
        detect: "GPU physMoving / physSpeedMps / physBestOpenSteer / physBestClearM；連續控制不硬切煞停。",
        retreat: "GPU physStuckPushing 1.1s → Push 5c-0 診斷脫困；死引擎 4.5s → 退 5d 點火。",
        emit: "方向=0.60導航+0.40開闊；油門隨淨空與前車連續滑動 0.34↔0.68（遇車微收油繞過）。",
        advance: "進入噴漆店 ≤20m（destInMinimap）→ 前進 6a 對準店門進庫。",
        adv: [{ to: "6a", why: "距噴漆店 ≤20m" }], ret: [{ to: "5c-0", why: "物理卡住進診斷" }, { to: "5d", why: "死引擎 4.5s" }] },
      "5b": { p: 5, row: 1, name: "先上馬路", short: "v231c 無視穿牆GPS",
        detect: "停車場連撞欄杆 ≥2 次觸發；監控 roadFrac≥0.38、physBestClearM≥6m、速度≥4m/s。",
        retreat: "開出過程中再度物理卡住 1.1s → Push 5c-0 診斷升級換招。",
        emit: "暫將穿欄杆 navSteer 歸零，100% 沿開闊語意道路出口開出大馬路。",
        advance: "GPU 確認已上開闊馬路穩定行駛 1.5s → 回到 5a 接回藍線導航。",
        adv: [{ to: "5a", why: "已上大馬路" }], ret: [{ to: "5c-0", why: "出口受阻" }] },
      "5c-0": { p: 5, kind: "router", name: "脫困診斷中樞", short: "分類卡況·換招路由",
        detect: "檢視 1.5s 轉向歷史、側牆 L/R、黃色車輛佔比、四面空曠底盤架空與車身翻滾角。",
        retreat: "連試 ≥3 招仍無位移或不可翻正 → 退 5d 棄車回 1b；連撞欄杆 → 轉 5b 先上馬路。",
        emit: "記錄 triedPlaybooks，挑選未試過的最佳劇本 Push 進入 5c-1..5c-6。",
        advance: "派發對應脫困劇本（5c-1..5c-6），成功即 Pop 返回 5a。",
        adv: [{ to: "5c-1", why: "擦牆" }, { to: "5c-2", why: "車陣" }, { to: "5c-3", why: "內角" }, { to: "5c-4", why: "三點調頭" }, { to: "5c-5", why: "卡底盤" }, { to: "5c-6", why: "翻車" }],
        ret: [{ to: "5b", why: "連撞欄杆上路" }, { to: "5d", why: "3輪失敗棄車" }] },
      "5c-1": { p: 5, kind: "pb", pbIdx: 0, name: "擦牆滑離", short: "Side-Scrape",
        detect: "一側貼牆摩擦且前方仍有斜向開口；呼叫來源 5c-0。",
        retreat: "1.4s 無位移 → 標記已試並 ↩ 退回 5c-0 換招。",
        emit: "短倒拉開貼牆角度（primReverseClear）→ 朝開闊側反打滑離（primCutSteerArc）。",
        advance: "GPU 位移 ≥1.5m 且速度 ≥3m/s → 清空已試並 Pop 返回 5a。",
        adv: [{ to: "5a", why: "脫困返航" }], ret: [{ to: "5c-0", why: "沒效退回換招" }] },
      "5c-2": { p: 5, kind: "pb", pbIdx: 1, name: "車陣切道", short: "Traffic Box-In",
        detect: "前後左右被多台車輛包夾（黃色車體主導）；呼叫來源 5c-0。",
        retreat: "切道受阻無進度 → 標記已試並 ↩ 退回 5c-0 換招。",
        emit: "往空隙側短倒讓角 → 滿舵切出鄰道空隙超車（不原地頂前車）。",
        advance: "成功切出車陣且車速恢復 → Pop 返回 5a。",
        adv: [{ to: "5a", why: "切道脫困" }], ret: [{ to: "5c-0", why: "沒效退回換招" }] },
      "5c-3": { p: 5, kind: "pb", pbIdx: 2, name: "內角脫鉤", short: "Inside-Corner",
        detect: "轉彎時車尾/車頭勾住內側轉角柱/花壇（lastSteerDir 同側卡死）。",
        retreat: "脫鉤失敗 → 標記已試並 ↩ 退回 5c-0 換招。",
        emit: "同向倒車脫鉤 → 先直推過轉角（primStraightPushPastCorner）再緩轉。",
        advance: "過角且位移 ≥1.5m → Pop 返回 5a。",
        adv: [{ to: "5a", why: "過角脫困" }], ret: [{ to: "5c-0", why: "沒效退回換招" }] },
      "5c-4": { p: 5, kind: "pb", pbIdx: 3, name: "三點調頭", short: "Wall Understeer",
        detect: "高速轉彎推頭撞上外側實牆/護欄（E331 c02 牆面頂死型）。",
        retreat: "單輪三點仍未解套 → 標記已試並 ↩ 退回 5c-0 升級（或轉 5b 先上馬路）。",
        emit: "單向升級長倒車 1.5→2.2s（l2=0.50, r2=0）→ 反向滿舵前打調頭轉出。",
        advance: "調頭完成且車速 ≥3m/s → Pop 返回 5a。",
        adv: [{ to: "5a", why: "調頭脫困" }], ret: [{ to: "5c-0", why: "沒效退回換招" }] },
      "5c-5": { p: 5, kind: "pb", pbIdx: 4, name: "卡底盤猛搖", short: "Chassis Rock",
        detect: "四面 BEV 開闊但車輪懸空/卡矮墩（R2 推空零位移）。",
        retreat: "猛搖仍卡死底盤 → 標記已試並 ↩ 退回 5c-0（連敗升級 5d 棄車）。",
        emit: "執行 primRockChassis：左右滿舵前後節奏猛搖把底盤震離矮墩。",
        advance: "輪胎重新抓地移動 ≥1.5m → Pop 返回 5a。",
        adv: [{ to: "5a", why: "震離脫困" }], ret: [{ to: "5c-0", why: "沒效退回換招" }] },
      "5c-6": { p: 5, kind: "pb", pbIdx: 5, name: "翻車翻正/棄車", short: "Flipped / Exit",
        detect: "地平線翻轉或側躺卡死無法行駛。",
        retreat: "翻正失敗 → 立即 ↩ 退回 5c-0 / 5d 按 △ 棄車重找。",
        emit: "執行 primRollFlipRecover 左右滿舵搖正；逾時即安全退入棄車。",
        advance: "翻正恢復四輪著地行駛 → Pop 返回 5a。",
        adv: [{ to: "5a", why: "翻正續開" }], ret: [{ to: "5c-0", why: "翻正失敗" }] },
      "5d": { p: 5, row: 5, name: "死引擎點火/棄車", short: "4.5s→(R)·棄車回1",
        detect: "GPU physEngineActive=false 且 physDeadEngineSec≥4.5s，或 5c-0 三輪脫困皆敗。",
        retreat: "連續 2 次點火失敗、車淹毀或 3 輪脫困皆敗 → △ 棄車退回 1b 找新車。",
        emit: "呼叫 3d 艙內 (R) 點火並給 2.5s 踩油門起步緩衝；不可救即 △ 棄車。",
        advance: "引擎發動開始移動 → 回到 5a 赴店巡航。",
        adv: [{ to: "5a", why: "點火起步成功" }], ret: [{ to: "1b", why: "失敗棄車回1" }] },

      "6a": { p: 6, row: 0, name: "對準店門連滾進庫", short: "鎖nav方向·r2進庫",
        detect: "destInMinimap 且距紅燈車庫門 ≤20m；嚴守 navSteer 方向不因街道反轉！",
        retreat: "車頭卡死門柱 1.1s → Push 5c-0 短倒重新對正。",
        emit: "停用 R3 回頭看與 5b 改道，鎖定店門方向穩踩 r2 直衝進門。",
        advance: "畫面跳出噴漆店選單 → 前進 6b 操作賣車選單。",
        adv: [{ to: "6b", why: "進店觸發選單" }], ret: [{ to: "5c-0", why: "門柱卡住重對" }] },
      "6b": { p: 6, row: 1, name: "噴漆店選單出售", short: "下按3格→✕出售",
        detect: "讀取店內選單 OCR（修理 / 重新噴漆 / 登記 / 出售 / 確定）。",
        retreat: "選單意外關閉仍在車內 → 退回 6a 再進門。",
        emit: "固定按「下鍵 3 格（選到出售）→ ✕ 出售 → ✕ 確認」。",
        advance: "偵測到現金入帳 OCR「已轉交您 $X」→ 前進 6c 結算。",
        adv: [{ to: "6c", why: "現金入帳成交" }], ret: [{ to: "6a", why: "選單關閉重進" }] },
      "6c": { p: 6, row: 2, name: "成交結算 → 衝雙賣", short: "清記憶回 1 找下車",
        detect: "人已回到店外步行畫面（physSeatedInCar=false），賣車紀錄入帳。",
        retreat: "無（本輪已完美成交）。",
        emit: "清空黑名單、車輛記憶與引擎計時器，立刻啟動下一輪。",
        advance: "直接前進回到 1b 環視找第二台車（衝雙賣）。",
        adv: [{ to: "1b", why: "開始下一台車" }], ret: [] }
    };

    const SCENARIOS = {
      happy: [
        { to: "1b", tr: "start", why: "開局步行，開始環視找車", stack: ["1b"] },
        { to: "1c", tr: "advance", why: "掃到路邊轎車，驗證可賣且無阻隔", stack: ["1c"] },
        { to: "2a", tr: "advance", why: "鎖定目標 3D 座標，調整 R 視角對準", stack: ["2a"] },
        { to: "2b", tr: "advance", why: "目標在中央，3 訊號閉環測距逼近", stack: ["2b"] },
        { to: "2c", tr: "advance", why: "走到 ≤2.2m，轉身面向駕駛座車門", stack: ["2c"] },
        { to: "3a", tr: "advance", why: "貼門到位，按 △ 觸發上車", stack: ["3a"] },
        { to: "3c", tr: "advance", why: "車門上鎖出現 (R) 環 → 硬鎖跑完勾鎖", stack: ["3c"] },
        { to: "3b", tr: "advance", why: "圓環填滿解鎖開門，進艙確認入座", stack: ["3b"] },
        { to: "4a", tr: "advance", why: "GPU 確認入座且引擎著 → 先開離現場", stack: ["4a"] },
        { to: "4b", tr: "advance", why: "拉開距離 → OPTIONS 開暫停選單進地圖", stack: ["4b"] },
        { to: "4c", tr: "advance", why: "進地圖頁 → 讀右上車卡確認售價可賣", stack: ["4c"] },
        { to: "4d", tr: "advance", why: "確認可賣 → 游標鎖定最近噴漆店設點", stack: ["4d"] },
        { to: "4e", tr: "advance", why: "藍線 GPS 設妥 → 關圖回駕駛", stack: ["4e"] },
        { to: "5a", tr: "advance", why: "馬路巡航（連續油門 0.34~0.68 敢開繞車）", stack: ["5a"] },
        { to: "6a", tr: "advance", why: "進入噴漆店 ≤20m → 鎖定店門方向連滾進庫", stack: ["6a"] },
        { to: "6b", tr: "advance", why: "觸發店內選單 → 下按 3 格→✕出售", stack: ["6b"] },
        { to: "6c", tr: "advance", why: "現金入帳成交！清空記憶準備下一台", stack: ["6c"] },
        { to: "1b", tr: "advance", why: "回到 1b 找第二台車衝雙賣", stack: ["1b"] }
      ],
      lockfail: [
        { to: "1b", tr: "start", why: "步行環視找車", stack: ["1b"] },
        { to: "1c", tr: "advance", why: "鎖定候選車 A", stack: ["1c"] },
        { to: "2a", tr: "advance", why: "視角對準車 A", stack: ["2a"] },
        { to: "2b", tr: "advance", why: "逼近車 A 車門", stack: ["2b"] },
        { to: "2c", tr: "advance", why: "≤2.2m 貼門到位", stack: ["2c"] },
        { to: "3a", tr: "advance", why: "按 △ 觸發上車", stack: ["3a"] },
        { to: "3c", tr: "advance", why: "進入硬鎖勾車鎖（跑滿完整週期）", stack: ["3c"] },
        { to: "3f", tr: "retreat", why: "異常：勾鎖逾時失敗 → 走唯一退路 3f（禁回 2！）", stack: ["3f"] },
        { to: "1b", tr: "advance", why: "○ 取消鎖具 + 黑名單車 A 30s + 拉開 1.2s → 硬回 1b 找新車 B", stack: ["1b"] },
        { to: "1c", tr: "advance", why: "自動跳過黑名單車 A，鎖定新車 B", stack: ["1c"] },
        { to: "2a", tr: "advance", why: "轉向新車 B 順利推進", stack: ["2a"] }
      ],
      fence: [
        { to: "4e", tr: "start", why: "停車場內設好 GPS 回到駕駛", stack: ["4e"], retTo: "", tried: [] },
        { to: "5a", tr: "advance", why: "依藍線 GPS 赴店（藍線直穿欄杆轉角）", stack: ["5a"], retTo: "", tried: [] },
        { to: "5c-0", tr: "retreat", why: "GPU physStuckPushing 觸發 → Push 脫困診斷中樞 5c-0", stack: ["5a", "5c-0"], retTo: "5a", tried: [] },
        { to: "5c-3", tr: "advance", why: "診斷為內角勾柱 → 派發劇本 5c-3 內角脫鉤", stack: ["5a", "5c-0", "5c-3"], retTo: "5a", tried: [] },
        { to: "5c-0", tr: "retreat", why: "5c-3 沒效！標記已試 ⊘ 並退回 5c-0 換招", stack: ["5a", "5c-0"], retTo: "5a", tried: ["5c-3"],
          loop: { active: true, pattern: "5c-0↔5c-3", count: 3, windowSec: 12.0 } },
        { to: "5c-4", tr: "advance", why: "自動避開已試 5c-3，升級派發 5c-4 三點調頭（長倒車）", stack: ["5a", "5c-0", "5c-4"], retTo: "5a", tried: ["5c-3"] },
        { to: "5b", tr: "advance", why: "連卡 2 次 → 切入「先上馬路」，暫把穿牆 GPS 歸零！", stack: ["5b"], retTo: "", tried: ["5c-3", "5c-4"] },
        { to: "5a", tr: "advance", why: "開上大馬路穩定 1.5s → Pop 返航 5a 全速赴店", stack: ["5a"], retTo: "", tried: [] },
        { to: "6a", tr: "advance", why: "抵達噴漆店 ≤20m → 鎖定店門方向連滾進庫", stack: ["6a"], retTo: "", tried: [] }
      ]
    };

    const BOX_H = 44, ROW_H = 56, TOP_Y = 44;
    let liveMode = true;
    let followLive = true;
    let activeCode = "";
    let inspectedCode = "1b";
    let completedSet = new Set();
    let traceLog = [];
    let liveReason = "";
    let liveCallStack = [];
    let liveReturnTo = "";
    let liveDepth = 0;
    let liveTriedPlaybooks = [];
    let liveLoopAlert = null;
    let liveHotspots = null;
    let playTimer = null;
    let pollInFlight = false;

    function normCode(raw) {
      const s = String(raw || "").trim();
      if (s === "5c") return "5c-0";
      return s;
    }

    function safeCode(raw) {
      const c = normCode(raw);
      return (NODES[c] || INT_NODES[c]) ? c : "";
    }

    function getNode(code) {
      const c = normCode(code);
      return NODES[c] || INT_NODES[c] || NODES["1b"];
    }

    function nodePos(code) {
      const c = normCode(code);
      const n = NODES[c];
      const st = STAGE_META[n.p - 1];
      if (c === "5a") return { x: st.x, y: 44, w: st.w, h: 42, cx: st.x + st.w / 2, cy: 65 };
      if (c === "5b") return { x: st.x, y: 94, w: st.w, h: 42, cx: st.x + st.w / 2, cy: 115 };
      if (c === "5c-0") return { x: st.x + 6, y: 152, w: st.w - 12, h: 38, cx: st.x + st.w / 2, cy: 171 };
      if (n.kind === "pb") {
        const col = n.pbIdx % 2;
        const row = Math.floor(n.pbIdx / 2);
        const w = 129, h = 38;
        const x = st.x + 6 + col * 137;
        const y = 212 + row * 44;
        return { x, y, w, h, cx: x + w / 2, cy: y + h / 2 };
      }
      if (c === "5d") return { x: st.x, y: 356, w: st.w, h: 42, cx: st.x + st.w / 2, cy: 377 };
      const y = TOP_Y + n.row * ROW_H;
      return { x: st.x, y, w: st.w, h: BOX_H, cx: st.x + st.w / 2, cy: y + BOX_H / 2 };
    }

    const ALL_EDGES = (() => {
      const edges = [];
      Object.entries(NODES).forEach(([from, n]) => {
        n.adv.forEach(a => edges.push({ from, to: a.to, kind: "adv", why: a.why }));
        n.ret.forEach(r => edges.push({ from, to: r.to, kind: "ret", why: r.why }));
      });
      return edges;
    })();

    function edgePathD(from, to, kind) {
      const a = nodePos(from), b = nodePos(to);
      const na = NODES[from], nb = NODES[to];
      if (from === "6c" && to === "1b") {
        return `M ${a.x + a.w} ${a.cy} C ${a.x + a.w + 18} ${a.cy}, 1192 12, 600 12 C 260 12, 6 22, ${b.x} ${b.cy}`;
      }
      if ((from === "3f" || from === "4c" || from === "5d") && to === "1b") {
        const busY = from === "3f" ? 426 : (from === "4c" ? 440 : 454);
        return `M ${a.cx} ${a.y + a.h} L ${a.cx} ${busY} L ${b.x - 10} ${busY} L ${b.x - 10} ${b.cy} L ${b.x} ${b.cy}`;
      }
      // Internal 5c-0 <-> 5c-1..5c-6 edges kept clean inside Stage 5 cluster
      if (from === "5c-0" && nb.kind === "pb") {
        return `M ${a.cx} ${a.y + a.h} Q ${a.cx} ${b.y - 6}, ${b.cx} ${b.y}`;
      }
      if (na.kind === "pb" && to === "5c-0") {
        const sideX = (na.pbIdx % 2 === 0) ? (a.x - 4) : (a.x + a.w + 4);
        const ex = (na.pbIdx % 2 === 0) ? (b.x + 8) : (b.x + b.w - 8);
        return `M ${(na.pbIdx % 2 === 0) ? a.x : (a.x + a.w)} ${a.cy} C ${sideX} ${a.cy}, ${sideX} ${b.cy}, ${ex} ${b.cy}`;
      }
      if (na.kind === "pb" && to === "5a") {
        const edgeX = (na.pbIdx % 2 === 0) ? 704 : 998;
        const sx = (na.pbIdx % 2 === 0) ? a.x : (a.x + a.w);
        const ex = (na.pbIdx % 2 === 0) ? b.x : (b.x + b.w);
        return `M ${sx} ${a.cy} C ${edgeX} ${a.cy}, ${edgeX} ${b.cy}, ${ex} ${b.cy}`;
      }
      if (na.p === nb.p) {
        if (na.row !== undefined && nb.row !== undefined && nb.row === na.row + 1) {
          return `M ${a.cx} ${a.y + a.h} L ${b.cx} ${b.y}`;
        }
        const sideX = kind === "adv" ? a.x + a.w + 10 : a.x - 10;
        const sx = kind === "adv" ? a.x + a.w : a.x;
        const ex = kind === "adv" ? b.x + b.w : b.x;
        return `M ${sx} ${a.cy} C ${sideX} ${a.cy}, ${sideX} ${b.cy}, ${ex} ${b.cy}`;
      }
      if (nb.p > na.p) {
        const midX = (a.x + a.w + b.x) / 2;
        return `M ${a.x + a.w} ${a.cy} C ${midX} ${a.cy}, ${midX} ${b.cy}, ${b.x} ${b.cy}`;
      }
      const midX = (a.x + b.x + b.w) / 2;
      const liftY = Math.min(a.cy, b.cy) - 18;
      return `M ${a.x} ${a.cy} Q ${midX} ${liftY}, ${b.x + b.w} ${b.cy}`;
    }

    function esc(s) {
      return String(s || "").replace(/[&<>"']/g, c => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" }[c]));
    }

    function renderCallStackAndLoop() {
      const stack = (liveCallStack && liveCallStack.length) ? liveCallStack : (activeCode ? [activeCode] : []);
      const chipsEl = document.getElementById("cs-chips");
      if (!stack.length) {
        chipsEl.innerHTML = `<span style="color:var(--muted);">待命中（無活躍呼叫堆疊）</span>`;
      } else {
        chipsEl.innerHTML = stack.map((raw, i) => {
          const c = safeCode(raw);
          const lbl = c ? `${c} ${getNode(c).name}` : esc(raw);
          const isTop = (i === stack.length - 1);
          const sep = i > 0 ? `<span style="color:var(--muted);font-weight:800;">›</span>` : "";
          const clickAttr = c ? `onclick="inspectNode('${c}')"` : "";
          return `${sep}<button class="cs-chip ${isTop ? 'top' : ''}" ${clickAttr}>${esc(lbl)}</button>`;
        }).join("");
      }
      const retEl = document.getElementById("cs-return");
      const retClean = safeCode(liveReturnTo);
      if (retClean) {
        retEl.textContent = `→ 返 ${retClean}`;
        retEl.style.display = "inline-flex";
      } else {
        retEl.style.display = "none";
      }
      const depthNum = liveDepth || stack.length;
      document.getElementById("cs-depth").textContent = depthNum > 0 ? `深度 ${depthNum}` : "";

      const triedWrap = document.getElementById("cs-tried-wrap");
      const triedChips = document.getElementById("cs-tried-chips");
      const cleanTried = (liveTriedPlaybooks || []).map(safeCode).filter(Boolean);
      if (cleanTried.length > 0) {
        triedWrap.style.display = "flex";
        triedChips.innerHTML = cleanTried.map(c =>
          `<button class="cs-tried" onclick="inspectNode('${c}')">${c} ${esc(getNode(c).name)}</button>`
        ).join("");
      } else {
        triedWrap.style.display = "none";
        triedChips.innerHTML = "";
      }

      const loopEl = document.getElementById("loop-alert-banner");
      if (liveLoopAlert && liveLoopAlert.active) {
        const pat = String(liveLoopAlert.pattern || "反覆震盪");
        const cnt = Number(liveLoopAlert.count || 0);
        const win = Number(liveLoopAlert.windowSec || 0);
        document.getElementById("loop-alert-text").textContent = `🔴 LOOP_ALERT 偵測到高頻震盪迴圈：${pat}`;
        document.getElementById("loop-alert-meta").textContent =
          (cnt > 0 ? `×${cnt} 次` : "") + (win > 0 ? ` / ${win.toFixed(1)}s 視窗` : "");
        loopEl.classList.add("show");
      } else {
        loopEl.classList.remove("show");
      }
    }

    function renderHotspots() {
      const hs = liveHotspots;
      const ticksEl = document.getElementById("hotspot-ticks");
      const listEl = document.getElementById("hotspot-list");
      const totalTicks = hs ? Number(hs.totalTicks || 0) : 0;
      ticksEl.textContent = `${totalTicks} ticks`;
      const topStates = (hs && Array.isArray(hs.topStates)) ? hs.topStates : [];
      const topEdges = (hs && Array.isArray(hs.topEdges)) ? hs.topEdges : [];
      if (!topStates.length && !topEdges.length) {
        listEl.innerHTML = `<div style="color:var(--muted);font-size:11.5px;padding:8px 2px;">尚無熱點統計。AI 運行後會即時統計耗時佔比最高的子狀態與反覆退回邊，協助定位瓶頸與卡死迴圈。</div>`;
        return;
      }
      let html = topStates.slice(0, 6).map(row => {
        const c = safeCode(row.code);
        const label = row.label || (c ? getNode(c).name : "");
        const pct = Math.max(0, Math.min(100, Number(row.pct || 0)));
        const hits = Number(row.hits || 0);
        const retreats = Number(row.retreats || 0);
        const retColor = retreats >= 3 ? "var(--error)" : "var(--success)";
        const clickAttr = c ? `onclick="inspectNode('${c}')"` : "";
        return `<div class="hs-row" ${clickAttr}>
          <div class="hs-top">
            <span><b class="mono" style="color:var(--primary);">${esc(c || row.code)}</b> ${esc(label)}</span>
            <span class="mono" style="font-weight:800;color:${retColor};">${pct.toFixed(1)}% · ${hits}次 · ↩${retreats}</span>
          </div>
          <div class="hs-bar-bg"><div class="hs-bar-fill" style="width:${pct.toFixed(1)}%;"></div></div>
        </div>`;
      }).join("");
      if (topEdges.length) {
        html += `<div class="hs-edges"><span style="color:var(--muted);font-size:10.5px;width:100%;">高頻切換邊 (Top Edges):</span>` +
          topEdges.slice(0, 6).map(e => {
            const f = safeCode(e.from) || String(e.from || "");
            const t = safeCode(e.to) || String(e.to || "");
            const cnt = Number(e.count || 0);
            return `<span class="hs-edge-pill">${esc(f)} → ${esc(t)} ×${cnt}</span>`;
          }).join("") + `</div>`;
      }
      listEl.innerHTML = html;
    }

    function renderAll() {
      const curPhase = (activeCode && NODES[activeCode]) ? NODES[activeCode].p : ((activeCode && INT_NODES[activeCode]) ? 0 : getNode(inspectedCode).p);
      const completedPhases = new Set([...completedSet].filter(c => NODES[c]).map(c => NODES[c].p));
      const triedSet = new Set((liveTriedPlaybooks || []).map(safeCode).filter(Boolean));

      renderCallStackAndLoop();
      renderHotspots();

      // 1. Stage Stepper
      document.getElementById("stage-stepper").innerHTML = STAGE_META.map(s => {
        const isCur = s.p === curPhase && !!activeCode;
        const isDone = !isCur && completedPhases.has(s.p);
        const cls = isCur ? "cur" : (isDone ? "done" : "");
        const icon = isCur ? "●" : (isDone ? "✓" : "○");
        return `<div class="step-cell ${cls}">${icon} ${esc(s.title)}</div>`;
      }).join("");

      // 2. Global Interrupt Chips
      document.getElementById("int-chips").innerHTML = Object.entries(INT_NODES).map(([code, n]) => {
        const cls = (activeCode === code) ? "active" : (inspectedCode === code ? "sel" : "");
        return `<button class="int-chip ${cls}" onclick="inspectNode('${code}')">${activeCode === code ? "⚡ " : ""}${code} ${esc(n.name)}</button>`;
      }).join("");

      // 3. SVG Graph
      const svg = document.getElementById("flow-svg");
      const lastEdge = traceLog.length > 0 ? traceLog[traceLog.length - 1] : null;
      const highlightCode = activeCode && NODES[activeCode] ? activeCode : (NODES[inspectedCode] ? inspectedCode : "1b");

      let out = `<defs>
        <marker id="m-adv" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--success)" />
        </marker>
        <marker id="m-ret" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--error)" />
        </marker>
        <marker id="m-cur" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--primary)" />
        </marker>
      </defs>`;

      STAGE_META.forEach(s => {
        const isCurCol = s.p === curPhase && !!activeCode;
        out += `<rect x="${s.x - 5}" y="22" width="${s.w + 10}" height="388" rx="8" fill="#09101d" opacity="0.90" stroke="${isCurCol ? 'var(--primary)' : 'var(--border)'}" stroke-width="${isCurCol ? 1.8 : 1}" />`;
        out += `<text x="${s.x + s.w / 2}" y="37" text-anchor="middle" font-size="12" font-weight="800" fill="${isCurCol ? 'var(--primary)' : 'var(--muted)'}">${esc(s.title)}</text>`;
      });

      // Stage 5 Nested Stuck Diagnostic Box (5c-0 -> 5c-1..5c-6)
      const st5 = STAGE_META[4];
      const in5cCluster = activeCode === "5c-0" || STUCK_PLAYBOOKS.includes(activeCode);
      out += `<rect x="${st5.x}" y="144" width="${st5.w}" height="202" rx="8" fill="#0a101d" stroke="${in5cCluster ? 'var(--orange)' : 'rgba(251,146,60,0.42)'}" stroke-width="${in5cCluster ? 1.8 : 1.1}" stroke-dasharray="${in5cCluster ? '' : '5 3'}" />`;
      out += `<text x="${st5.x + st5.w / 2}" y="203" text-anchor="middle" font-size="10.2" font-weight="800" fill="var(--orange)">↓ 派發劇本 · ↩ 沒效退回 5c-0 換招</text>`;

      ALL_EDGES.forEach(e => {
        const isFromHi = e.from === highlightCode;
        const isToHi = e.to === highlightCode;
        const isJustWalked = lastEdge && normCode(lastEdge.from) === e.from && normCode(lastEdge.to) === e.to;
        const hi = isFromHi || isToHi || isJustWalked;
        const stroke = isJustWalked ? "var(--primary)" : (e.kind === "adv" ? "var(--success)" : "var(--error)");
        const marker = isJustWalked ? "url(#m-cur)" : (e.kind === "adv" ? "url(#m-adv)" : "url(#m-ret)");
        const dash = e.kind === "ret" ? 'stroke-dasharray="5 3"' : "";
        const op = hi ? 0.95 : 0.11;
        const sw = isJustWalked ? 3.0 : (isFromHi ? 2.0 : (isToHi ? 1.5 : 1.0));
        out += `<path class="edge-path" d="${edgePathD(e.from, e.to, e.kind)}" fill="none" stroke="${stroke}" stroke-width="${sw}" ${dash} opacity="${op}" marker-end="${marker}" />`;
      });

      const hiNode = NODES[highlightCode] || NODES["1b"];
      Object.entries(NODES).forEach(([code, n]) => {
        const pos = nodePos(code);
        const isCur = (code === activeCode);
        const isTried = !isCur && triedSet.has(code);
        const isInsp = (code === inspectedCode && !isCur);
        const isDone = !isCur && !isTried && completedSet.has(code);
        const isNextAdv = hiNode.adv.some(a => a.to === code);
        const isNextRet = hiNode.ret.some(r => r.to === code);

        let stroke = "var(--border)", sw = 1.2, fill = "var(--card-hi)", badgeBg = "#0a1220", badgeFg = "var(--fg)", dashAttr = "";
        if (isCur) { stroke = "var(--primary)"; sw = 2.6; fill = "#0c2538"; badgeBg = "var(--primary)"; badgeFg = "var(--primary-fg)"; }
        else if (isTried) { stroke = "var(--orange)"; sw = 1.5; fill = "#1a1312"; badgeBg = "#431407"; badgeFg = "#fdba74"; dashAttr = 'stroke-dasharray="4 2"'; }
        else if (isDone) { stroke = "var(--success)"; sw = 1.8; fill = "#092116"; badgeBg = "var(--success)"; badgeFg = "#04210f"; }
        else if (isInsp) { stroke = "var(--warning)"; sw = 2.0; }
        else if (isNextAdv) { stroke = "var(--success)"; sw = 1.5; }
        else if (isNextRet) { stroke = "var(--error)"; sw = 1.5; }

        const mark = isCur ? "●" : (isTried ? "⊘" : (isDone ? "✓" : ""));
        const markColor = isCur ? "var(--primary)" : (isTried ? "var(--orange)" : "var(--success)");
        const badgeW = code.length >= 4 ? 36 : 26;
        const nameX = pos.x + 6 + badgeW + 5;
        const nameFont = n.kind === "pb" ? 10.6 : 11.4;
        const shortFont = n.kind === "pb" ? 9.6 : 10.5;
        const nameY = n.kind === "pb" || code === "5c-0" ? (pos.y + 17) : (pos.y + 19);
        const shortY = n.kind === "pb" || code === "5c-0" ? (pos.y + 32) : (pos.y + 37);
        const nameStyle = isTried ? 'text-decoration="line-through" opacity="0.58"' : "";

        out += `<g class="node-g" onclick="inspectNode('${code}')">
          <rect class="box ${isCur ? 'active-pulse' : ''}" x="${pos.x}" y="${pos.y}" width="${pos.w}" height="${pos.h}" rx="6.5" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" ${dashAttr} />
          <rect x="${pos.x + 5}" y="${pos.y + 5}" width="${badgeW}" height="16" rx="4" fill="${badgeBg}" />
          <text x="${pos.x + 5 + badgeW / 2}" y="${pos.y + 16.5}" text-anchor="middle" font-size="${code.length >= 4 ? 10.2 : 11.2}" font-family="monospace" font-weight="800" fill="${badgeFg}">${code}</text>
          <text x="${nameX}" y="${nameY}" font-size="${nameFont}" font-weight="700" fill="var(--fg)" ${nameStyle}>${esc(n.name)}</text>
          <text x="${pos.x + 7}" y="${shortY}" font-size="${shortFont}" fill="var(--muted)" ${isTried ? 'opacity="0.55"' : ''}>${esc(n.short)}</text>
          ${mark ? `<text x="${pos.x + pos.w - 7}" y="${nameY}" text-anchor="end" font-size="11.5" font-weight="900" fill="${markColor}">${mark}</text>` : ""}
        </g>`;
      });

      svg.innerHTML = out;

      // 4. Selected State 4-Step Inspector
      const cur = getNode(inspectedCode);
      document.getElementById("ins-code").textContent = inspectedCode;
      document.getElementById("ins-name").textContent = cur.name;
      document.getElementById("ins-stage").textContent = cur.p > 0 ? STAGE_META[cur.p - 1].title : "⚡ 全域中斷";
      document.getElementById("s-detect").textContent = cur.detect;
      document.getElementById("s-retreat").textContent = cur.retreat;
      document.getElementById("s-emit").textContent = cur.emit;
      document.getElementById("s-advance").textContent = cur.advance;

      const btns = [];
      (cur.adv || []).forEach(a => {
        const tgt = safeCode(a.to);
        if (!tgt) return;
        const fn = liveMode ? `inspectNode('${tgt}')` : `walkDemo('${tgt}','advance','${esc(a.why)}')`;
        btns.push(`<button onclick="${fn}" class="walk-btn" style="border-color:var(--success);color:var(--success);">前進 → ${tgt} (${esc(a.why)})</button>`);
      });
      (cur.ret || []).forEach(r => {
        const tgt = safeCode(r.to);
        if (!tgt) return;
        const fn = liveMode ? `inspectNode('${tgt}')` : `walkDemo('${tgt}','retreat','${esc(r.why)}')`;
        btns.push(`<button onclick="${fn}" class="walk-btn" style="border-color:var(--error);color:var(--error);">退回 ↩ ${tgt} (${esc(r.why)})</button>`);
      });
      document.getElementById("ins-walk-btns").innerHTML = btns.join("");

      // 5. Trace Log (64-step ring)
      document.getElementById("trace-count").textContent = `${traceLog.length} 步 · ✓${completedSet.size}`;
      const list = document.getElementById("trace-list");
      if (!traceLog.length) {
        list.innerHTML = `<div style="color:var(--muted);font-size:11.5px;padding:8px 2px;">尚無切換紀錄。啟動 AI 後，PS5 實機每次子狀態推進 / 退回 / 中斷（最多保留 64 步）會即時顯示於此。</div>`;
      } else {
        list.innerHTML = traceLog.slice().reverse().map((item, idx) => {
          const stepNo = traceLog.length - idx;
          const tr = String(item.transition || item.tr || "advance").toLowerCase();
          const isRet = tr === "retreat";
          const isInt = tr === "interrupt";
          const col = isInt ? "var(--warning)" : (isRet ? "var(--error)" : (tr === "advance" ? "var(--success)" : "var(--primary)"));
          const lbl = isInt ? "中斷" : (isRet ? "退回" : (tr === "advance" ? "前進" : "起點"));
          const fromC = normCode(item.from);
          const toC = normCode(item.to);
          const safeTo = safeCode(toC);
          const arrow = fromC ? `${esc(fromC)} ${isRet ? "↩" : (isInt ? "⚡" : "→")} ${esc(toC)}` : `起點 ${esc(toC)}`;
          const why = item.reason || item.why || "";
          const clickAttr = safeTo ? `onclick="inspectNode('${safeTo}')"` : "";
          return `<div class="trace-item" ${clickAttr} style="cursor:pointer;">
            <div class="trace-top">
              <span class="mono" style="font-weight:800;">#${stepNo} ${arrow}</span>
              <span class="tr-tag" style="color:${col};border-color:${col};">${lbl}</span>
            </div>
            ${why ? `<div style="color:var(--muted);">${esc(why)}</div>` : ""}
          </div>`;
        }).join("");
      }

      document.getElementById("btn-follow-live").style.display = (liveMode && !followLive) ? "inline-flex" : "none";
    }

    function stopDemo() {
      if (playTimer) { clearInterval(playTimer); playTimer = null; }
    }

    function toggleLiveMode() {
      stopDemo();
      liveMode = !liveMode;
      followLive = liveMode;
      const b = document.getElementById("btn-live-toggle");
      b.textContent = liveMode ? "📡 即時 PS5：ON (250ms)" : "🎬 離線演示模式（點切回即時）";
      b.className = liveMode ? "btn live-on" : "btn warn";
      document.getElementById("mode-hint").textContent = liveMode
        ? "📡 LIVE 250ms 自動輪詢 PS5 即時狀態"
        : "🎬 離線演示模式：點選節點或上方演示按鈕模擬狀態機推進";
      if (liveMode) pollLiveOnce();
      else renderAll();
    }

    function resumeFollowLive() {
      followLive = true;
      if (activeCode) inspectedCode = activeCode;
      renderAll();
    }

    function inspectNode(raw) {
      const code = safeCode(raw);
      if (!code) return;
      if (liveMode) {
        followLive = (code === activeCode);
        inspectedCode = code;
        renderAll();
      } else {
        stopDemo();
        const cur = getNode(activeCode || inspectedCode);
        const advMatch = (cur.adv || []).find(a => a.to === code);
        const retMatch = (cur.ret || []).find(r => r.to === code);
        if (advMatch) { walkDemo(code, "advance", advMatch.why); return; }
        if (retMatch) { walkDemo(code, "retreat", retMatch.why); return; }
        activeCode = code;
        inspectedCode = code;
        liveCallStack = [code];
        liveDepth = 1;
        traceLog.push({ from: "", to: code, transition: "start", reason: `檢視 ${code} ${getNode(code).name}` });
        renderAll();
      }
    }

    function walkDemo(targetRaw, tr, why) {
      const target = safeCode(targetRaw);
      if (!target) return;
      stopDemo();
      if (tr === "advance" && activeCode) completedSet.add(activeCode);
      traceLog.push({ from: activeCode, to: target, transition: tr, reason: why });
      if (traceLog.length > 64) traceLog = traceLog.slice(-64);
      activeCode = target;
      inspectedCode = target;
      liveCallStack = [target];
      liveDepth = 1;
      renderAll();
    }

    function buildDemoHotspots(log) {
      const counts = {};
      const retreats = {};
      const edges = {};
      log.forEach(item => {
        const t = normCode(item.to);
        const f = normCode(item.from);
        if (t) {
          counts[t] = (counts[t] || 0) + 1;
          if (item.transition === "retreat") retreats[t] = (retreats[t] || 0) + 1;
        }
        if (f && t) {
          const k = `${f}|${t}`;
          edges[k] = (edges[k] || 0) + 1;
        }
      });
      const total = Object.values(counts).reduce((a, b) => a + b, 0) || 1;
      const topStates = Object.entries(counts)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 6)
        .map(([code, hits]) => ({
          code,
          label: getNode(code).name,
          hits,
          pct: (hits * 100) / total,
          retreats: retreats[code] || 0
        }));
      const topEdges = Object.entries(edges)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 6)
        .map(([k, count]) => {
          const [from, to] = k.split("|");
          return { from, to, count };
        });
      return { totalTicks: total, topStates, topEdges };
    }

    function startScenario(name) {
      stopDemo();
      liveMode = false;
      followLive = false;
      const b = document.getElementById("btn-live-toggle");
      b.textContent = "🎬 離線演示中（點切回即時）";
      b.className = "btn warn";
      document.getElementById("mode-hint").textContent = "🎬 離線演示播放中 — 點上方綠色按鈕隨時切回 PS5 即時監看";
      const seq = SCENARIOS[name];
      if (!seq || !seq.length) return;
      completedSet = new Set();
      const first = seq[0];
      activeCode = normCode(first.to);
      inspectedCode = activeCode;
      liveCallStack = first.stack ? first.stack.slice() : [activeCode];
      liveReturnTo = first.retTo || "";
      liveDepth = liveCallStack.length;
      liveTriedPlaybooks = first.tried ? first.tried.slice() : [];
      liveLoopAlert = first.loop || null;
      traceLog = [{ from: "", to: activeCode, transition: "start", reason: first.why }];
      liveHotspots = buildDemoHotspots(traceLog);
      renderAll();
      let idx = 1;
      playTimer = setInterval(() => {
        if (idx >= seq.length) { stopDemo(); return; }
        const step = seq[idx++];
        const nextCode = normCode(step.to);
        if (step.tr === "advance") completedSet.add(activeCode);
        traceLog.push({ from: activeCode, to: nextCode, transition: step.tr, reason: step.why });
        if (traceLog.length > 64) traceLog = traceLog.slice(-64);
        activeCode = nextCode;
        inspectedCode = nextCode;
        liveCallStack = step.stack ? step.stack.slice() : [nextCode];
        liveReturnTo = step.retTo || "";
        liveDepth = liveCallStack.length;
        liveTriedPlaybooks = step.tried ? step.tried.slice() : [];
        liveLoopAlert = step.loop || null;
        liveHotspots = buildDemoHotspots(traceLog);
        renderAll();
      }, 950);
    }

    async function pollLiveOnce() {
      if (!liveMode || pollInFlight) return;
      pollInFlight = true;
      try {
        const r = await fetch("/api/v3/fsm/status", { cache: "no-store" });
        const d = await r.json();
        const connPill = document.getElementById("live-conn-pill");
        const hfsmPill = document.getElementById("live-hfsm-pill");
        const rsnEl = document.getElementById("live-reason-text");
        const stack = Array.isArray(d.activeCallStack) ? d.activeCallStack : [];
        document.getElementById("live-stack-text").textContent = "SF: " + (stack.length ? stack.join(" → ") : (d.entrySkill || "-"));
        document.getElementById("live-tag-text").textContent = "tag: " + (d.lastTag || "-");

        if (d.active) {
          connPill.textContent = "🟢 PS5 AI 執行中 (250ms)";
          connPill.className = "live-pill ok";
        } else {
          connPill.textContent = "⚪ PS5 AI 待命 (250ms)";
          connPill.className = "live-pill idle";
        }

        const h = d.hfsm;
        if (h && h.code) {
          activeCode = normCode(h.code);
          const isInt = (Number(h.phase) === 0) || activeCode.toUpperCase().startsWith("INT-");
          const tr = String(h.transition || "");
          const dir = isInt ? "⚡" : (tr === "retreat" ? "↩" : (tr === "advance" ? "↗" : "●"));
          hfsmPill.textContent = `${dir} ${activeCode} ${h.label || ""}`.trim();
          hfsmPill.className = isInt ? "live-pill int" : "live-pill ok";
          liveReason = h.reason || "";
          rsnEl.textContent = liveReason ? `原因: ${liveReason}` : "";
          const rawStack = Array.isArray(h.callStack) ? h.callStack : (Array.isArray(d.hfsmCallStack) ? d.hfsmCallStack : []);
          liveCallStack = rawStack.map(normCode).filter(Boolean);
          liveReturnTo = normCode(h.returnTo || d.hfsmReturnTo || "");
          liveDepth = Number(h.depth || liveCallStack.length || 0);
          const rawTried = Array.isArray(h.triedPlaybooks) ? h.triedPlaybooks : (Array.isArray(d.hfsmTriedPlaybooks) ? d.hfsmTriedPlaybooks : []);
          liveTriedPlaybooks = rawTried.map(normCode).filter(Boolean);
          liveLoopAlert = (h.loopAlert && typeof h.loopAlert === "object") ? h.loopAlert
            : ((d.hfsmLoopAlert && typeof d.hfsmLoopAlert === "object") ? d.hfsmLoopAlert : null);
          liveHotspots = (h.hotspots && typeof h.hotspots === "object") ? h.hotspots
            : ((d.hfsmHotspots && typeof d.hfsmHotspots === "object") ? d.hfsmHotspots : null);
          const comp = Array.isArray(h.completedCodes) ? h.completedCodes : (Array.isArray(d.hfsmCompletedCodes) ? d.hfsmCompletedCodes : []);
          completedSet = new Set(comp.map(normCode).filter(Boolean));
          const hist = Array.isArray(h.history) ? h.history : (Array.isArray(d.hfsmHistory) ? d.hfsmHistory : []);
          traceLog = hist.slice(-64);
          if (followLive && safeCode(activeCode)) inspectedCode = activeCode;
        } else {
          activeCode = "";
          hfsmPill.textContent = d.active ? "舊版 FSM（未送出 act.hfsm）" : "等待啟動 AI 進入狀態機";
          hfsmPill.className = "live-pill idle";
          rsnEl.textContent = "";
          liveCallStack = Array.isArray(d.hfsmCallStack) ? d.hfsmCallStack.map(normCode).filter(Boolean) : [];
          liveReturnTo = normCode(d.hfsmReturnTo || "");
          liveDepth = liveCallStack.length;
          liveTriedPlaybooks = Array.isArray(d.hfsmTriedPlaybooks) ? d.hfsmTriedPlaybooks.map(normCode).filter(Boolean) : [];
          liveLoopAlert = (d.hfsmLoopAlert && typeof d.hfsmLoopAlert === "object") ? d.hfsmLoopAlert : null;
          liveHotspots = (d.hfsmHotspots && typeof d.hfsmHotspots === "object") ? d.hfsmHotspots : null;
          if (Array.isArray(d.hfsmCompletedCodes)) completedSet = new Set(d.hfsmCompletedCodes.map(normCode).filter(Boolean));
          if (Array.isArray(d.hfsmHistory)) traceLog = d.hfsmHistory.slice(-64);
        }
        renderAll();
      } catch (e) {
        const connPill = document.getElementById("live-conn-pill");
        connPill.textContent = "🔴 無法連線 /api/v3/fsm/status";
        connPill.className = "live-pill int";
      } finally {
        pollInFlight = false;
      }
    }

    renderAll();
    pollLiveOnce();
    setInterval(() => { if (!document.hidden && liveMode) pollLiveOnce(); }, 250);
  </script>
</body>
</html>"""


@app.get("/hfsm", response_class=HTMLResponse)
@app.get("/hfsm/", response_class=HTMLResponse)
async def hfsm_flow_page() -> HTMLResponse:
    return HTMLResponse(HFSM_FLOW_HTML, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


@app.get("/bev3d", response_class=HTMLResponse)
@app.get("/bev3d/", response_class=HTMLResponse)
async def bev3d_viewer_page() -> HTMLResponse:
    return HTMLResponse(BEV3D_HTML, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


@app.get("/scoreboard", response_class=HTMLResponse)
async def scoreboard_page() -> HTMLResponse:
    return HTMLResponse(SCOREBOARD_HTML, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
