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
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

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

    is_running = bool(v22.get("aiRunning")) or bool(v22.get("fsdHudEnabled")) or vis_hz > 0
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
    assert _client is not None
    w = max(2.0, min(600.0, float(window)))
    try:
        r = await _client.get(f"{UPSTREAM}/api/compute_timeline?window={w:g}", timeout=4.0)
        return Response(
            content=r.content,
            status_code=r.status_code,
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc), "spans": [], "taskStats": []}, status_code=502)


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
    "opt_a_driving_shield": "🛡️ 駕車深度護盾 (opt_a)",
    "opt_a_toggle_shield": "🎛️ 可切換護盾 (toggle)",
    "steal_and_sell_car": "💰 偷車賣車完整技能",
    "steal_car": "🚗 偷車技能",
    "qte_lockpick": "🔓 勾鎖/點火 R環 QTE",
    "qte_mash_square": "⬜ 方塊連按 QTE",
    "qte_prompt_guard": "⚡ 互動提示守衛",
}


def _build_fsm_lamps_payload(raw_status: Dict[str, Any], v3: Dict[str, Any]) -> Dict[str, Any]:
    bs = raw_status.get("blockStats") or {}
    def _b(key: str) -> tuple[float, int]:
        st = bs.get(key) or {}
        return (round(float(st.get("hz") or 0.0), 1), int(st.get("count") or 0))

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
    static_loaded = bool(min_fsm.get("staticGuardsLoadedFromDisk", False))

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

    # 1. Skill FSM Lamps (JS Skills + Native S0 Branches)
    skill_lamps: List[Dict[str, Any]] = []
    discovered = _list_fsm_skill_scripts()
    if entry_skill and entry_skill not in discovered:
        discovered = [entry_skill] + discovered
    for stem in discovered:
        is_loaded = (entry_skill == stem)
        tag_matches = bool(last_tag) and (
            last_tag.startswith(stem)
            or (stem == "opt_a_driving_shield" and last_tag.startswith("opt_a_"))
            or (stem == "qte_lockpick" and "lockpick" in last_tag.lower())
            or (stem == "qte_mash_square" and "mash" in last_tag.lower())
            or (stem == "qte_prompt_guard" and "prompt" in last_tag.lower())
        )
        is_lit = bool(min_active and (is_loaded or tag_matches))
        skill_lamps.append({
            "id": stem,
            "kind": "js_skill",
            "title": _SKILL_TITLES_ZH.get(stem, f"🧩 {stem}"),
            "loaded": is_loaded,
            "lit": is_lit,
            "lastTag": last_tag if (is_loaded or tag_matches) else "",
            "count": step_count if is_loaded else 0,
            "status": (f"⚡ 作用中 · {last_tag or 'running'}" if is_lit else (f"🟡 已載入待命 ({step_count}步)" if is_loaded else "⚪ 磁碟就緒")),
        })

    s1_raw = str(v3.get("s1State") or "unknown")
    fsm_ov = str(v3.get("fsmOverride") or "NONE")
    is_qte = (str(v3.get("s1QTE") or "none") != "none") or ("QTE" in fsm_ov)
    is_vlm = bool(v3.get("needsVLMMenuAssist") or v3.get("vlmTuningActive") or v3.get("mapSearchRunning"))
    is_drv = (s1_raw == "in_vehicle") and not is_hum
    is_foot = (s1_raw in ("on_foot", "water", "indoors")) and not is_hum
    drv_hz, drv_cnt = _b("br_drive")
    foot_hz, foot_cnt = _b("br_onfoot")
    qte_hz, qte_cnt = _b("qte")
    vlm_hz, vlm_cnt = _b("br_menu")
    hum_hz, hum_cnt = _b("br_reflex")

    for bid, title, lit, hz, cnt, st_txt in [
        ("s0_drive", "🚗 S0 駕車分支", ai_on and is_drv, drv_hz, drv_cnt, "控車中" if (ai_on and is_drv) else ("車內待機" if is_drv else "待機")),
        ("s0_onfoot", "🚶 S0 步行分支", ai_on and is_foot, foot_hz, foot_cnt, "步行控制" if (ai_on and is_foot) else ("步行待機" if is_foot else "待機")),
        ("s0_qte", "⚡ S0 QTE 反射", is_qte, qte_hz, qte_cnt, f"觸發: {v3.get('s1QTE','none')}" if is_qte else "待命"),
        ("s0_vlm_menu", "📋 VLM 選單/地圖", is_vlm, vlm_hz, vlm_cnt, "VLM 接手中" if is_vlm else "休眠"),
        ("s0_human", "🎮 人類手把接管", is_hum, hum_hz, hum_cnt, "實體手把接管中" if is_hum else "待命"),
    ]:
        skill_lamps.append({
            "id": bid,
            "kind": "s0_branch",
            "title": title,
            "loaded": True,
            "lit": bool(lit),
            "hz": hz,
            "count": cnt,
            "status": st_txt,
        })

    # 2. Guard FSM Lamps (Static JS Guards K2-K5 + V3 Native Safety + Rule Engine)
    guard_lamps: List[Dict[str, Any]] = []
    wd = v3.get("watchdogK1K5") or {}
    k3 = wd.get("k3") or {}
    k4 = wd.get("k4") or {}
    k5 = wd.get("k5") or {}
    k2_trig = bool(emerg_stop and "K2" in stop_reason)
    k3_trig = bool(guard_flags.get("k3NeedsHotwire") or k3.get("alert"))
    k4_trig = bool(k4.get("alert") or (emerg_stop and "K4" in stop_reason))
    k5_trig = bool(k5.get("alert") or (emerg_stop and "K5" in stop_reason))

    for gid, title, armed, trig, st_txt in [
        ("guard_k2_zero_motion", "🛑 K2 零位移急停", static_loaded, k2_trig, stop_reason if k2_trig else ("監控中 (30s)" if static_loaded else "未載入")),
        ("guard_k3_unignited", "🔑 K3 未點火偵測", static_loaded, k3_trig, f"需點火 ({k3.get('unignitedSec',0)}s)" if k3_trig else f"監控中 ({k3.get('unignitedSec',0)}s)"),
        ("guard_k4_water_stuck", "🌊 K4 水中卡死守衛", static_loaded, k4_trig, f"水中停滯 ({k4.get('waterStallSec',0)}s)" if k4_trig else f"監控中 ({k4.get('waterStallSec',0)}s)"),
        ("guard_k5_single_state", "⏱️ K5 單態逾時鎖", static_loaded, k5_trig, f"逾時警報 ({k5.get('dwellSec',0)}s)" if k5_trig else f"監控中 ({k5.get('dwellSec',0)}s)"),
    ]:
        guard_lamps.append({
            "id": gid, "kind": "static_guard", "title": title,
            "armed": armed, "triggered": trig, "lit": trig, "count": 1 if trig else 0, "status": st_txt,
        })

    is_brk = bool(v3.get("safetyBrakeActive"))
    is_lowc = bool(v3.get("lowConfCaution"))
    rlb = v3.get("ruleLoopBreaker") or {}
    is_rlb = bool(rlb.get("active"))
    stage_lock_on = bool(v3.get("intentStageLockEnabled", True))
    brk_hz, brk_cnt = _b("v3_brake")

    for gid, title, armed, trig, cnt, st_txt in [
        ("guard_safety_brake", "🚨 V3 安全急煞", True, is_brk, brk_cnt, f"急煞介入! risk={round(float(v3.get('riskProbCal') or 0)*100)}%" if is_brk else f"警戒中 risk={round(float(v3.get('riskProbCal') or 0)*100)}%"),
        ("guard_low_conf", "⚠️ 低信心減速", True, is_lowc, 0, f"減速保護 conf={round(float(v3.get('actConf') or 0)*100)}%" if is_lowc else f"正常 conf={round(float(v3.get('actConf') or 0)*100)}%"),
        ("guard_loop_breaker", "🔁 規則破迴圈", True, is_rlb, int(v3.get("ruleLoopBreakerCount") or 0), f"破迴圈中 ({v3.get('lastBrokenRule','')})" if is_rlb else f"待命 (累計 {int(v3.get('ruleLoopBreakerCount') or 0)} 次)"),
        ("guard_stage_lock", "🔒 階段防倒退鎖", stage_lock_on, False, int(v3.get("stageRegressionCount") or 0), f"鎖定中 (倒退 {int(v3.get('stageRegressionCount') or 0)} 次)" if stage_lock_on else "已關閉"),
    ]:
        guard_lamps.append({
            "id": gid, "kind": "v3_safety", "title": title,
            "armed": armed, "triggered": trig, "lit": trig or (gid == "guard_stage_lock" and stage_lock_on),
            "count": cnt, "status": st_txt,
        })

    # V3 Rule Engine per-rule lamps
    re_rules = ((v3.get("ruleEngine") or {}).get("rules")) or []
    for r in re_rules:
        mode = str(r.get("mode") or "off")
        fired = bool(r.get("firedThisFrame", False))
        fcnt = int(r.get("activeFireCount") or 0)
        reason = str(r.get("lastReason") or "")
        guard_lamps.append({
            "id": str(r.get("id") or "rule"),
            "kind": "rule_engine",
            "stageLabel": str(r.get("stageLabel") or ""),
            "title": f"⚖️ {r.get('titleZh') or r.get('id')}",
            "mode": mode,
            "armed": mode == "active",
            "triggered": fired,
            "lit": fired,
            "count": fcnt,
            "status": (f"⚡ 介入! {reason[:40]}" if fired else f"{mode} · 累計 {fcnt} 次"),
        })

    return {
        "ok": True,
        "ts": round(time.time(), 3),
        "modelVersion": str(v3.get("modelVersion") or "V3.3-FlowWarp-PhysRisk"),
        "connected": bool(v3.get("connected", raw_status.get("connected", False))),
        "aiRunning": ai_on,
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
            "minimapVisible": bool(v3.get("minimapVisible", True)),
            "hasRoad": bool(v3.get("hasRoad", False)),
            "roadCenterX": round(float(v3.get("roadCenterX") or 0.0), 3),
            "motionEma": round(float(v3.get("motionEma") or 0.0), 4),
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
            "lastTag": last_tag,
            "stepCount": step_count,
            "emergencyStop": emerg_stop,
            "stopReason": stop_reason,
            "staticGuardsLoadedFromDisk": static_loaded,
        },
        "skillFsmLamps": skill_lamps,
        "guardFsmLamps": guard_lamps,
        "litSkills": [x["id"] for x in skill_lamps if x["lit"]],
        "litGuards": [x["id"] for x in guard_lamps if x["triggered"]],
        "armedGuards": [x["id"] for x in guard_lamps if x["armed"]],
    }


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
.wrap{max-width:1180px;margin:0 auto;padding:8px 10px 44px;}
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

.hero-grid{display:grid;grid-template-columns:1fr;gap:8px;margin-bottom:8px;}
.media-col{display:flex;flex-direction:column;gap:8px;min-width:0;width:100%;}
.vbox{position:relative;width:100%;aspect-ratio:16/9;max-height:72vh;background:#020617;border:1px solid var(--bd);border-radius:10px;overflow:hidden;display:flex;align-items:center;justify-content:center;}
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
  display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;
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
</style>
</head>
<body>
<div class="wrap">
  <div class="bar">
    <span class="pill desk-only" id="pConn">⚪ 連線中</span>
    <span class="pill mono desk-only" id="pFps">0 FPS</span>
    <span class="pill desk-only" id="pBranch">待命</span>
    <span class="pill mono desk-only" id="pHud">HP - • ★0</span>
    <div class="spacer desk-only"></div>
    <button class="desk-only" id="bFsd" onclick="toggleFsdHud()">👁️ 模型預覽</button>
    <button class="desk-only" id="bAr" onclick="toggleVideoAr()" style="display:none;">🎨 畫面疊層</button>
    <button class="on desk-only" id="bMode" onclick="toggleMode()">⚡ H.264 60fps</button>
    <button class="desk-only" id="bVis" onclick="toggleVideo()">👁 隱藏畫面</button>
    <button id="bConn" class="ok" onclick="act(lite.connected?'disconnect':'connect')">⚡ 連線</button>
    <button id="bAi" onclick="act(lite.aiRunning?'stop_ai':'start_ai')">▶ 開始 AI</button>
  </div>

  <nav class="tabs" aria-label="主導覽列">
    <button class="tab on" data-t="models" onclick="setTab('models')"><span class="tico">📊</span><span class="tlbl">模型輸出</span></button>
    <button class="tab" data-t="tree" onclick="setTab('tree')"><span class="tico">🌳</span><span class="tlbl">決策與意圖</span></button>
    <button class="tab" data-t="xpu" onclick="setTab('xpu')"><span class="tico">⚡</span><span class="tlbl">xPU佔用</span></button>
    <button class="tab" data-t="pad" onclick="setTab('pad')"><span class="tico">🎮</span><span class="tlbl">手把</span></button>
  </nav>

  <div class="hero-grid" style="margin-bottom:6px;">
    <div class="media-col">
      <div class="vbox" id="vbox">
        <span class="vbadge desk-only" id="vBadge">連線串流中...</span>
        <canvas id="cVideo"></canvas>
        <img id="iVideo" alt="PS5">
        <canvas id="cFsdHud"></canvas>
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
            <div class="m-card">
              <div class="m-ctitle"><span>🌊 深度預測 (V3 Depth)</span><span class="mono" id="mDepSummary" style="color:#94a3b8;font-size:10px;">L/C/R -</span></div>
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
            <div class="m-card">
              <div class="m-ctitle"><span>🎨 V3 8類語意分割 (SemSeg)</span><span class="mono" id="mSemSummary" style="color:#bae6fd;font-size:10px;">路面 - • 水域 0%</span></div>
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
              <div class="m-brow"><span style="color:#86efac;">動作信心</span><div class="m-btrack"><div class="m-bfill" id="barActConf" style="width:100%;background:#22c55e;"></div></div><span id="txtActConf" style="text-align:right;">100%</span></div>
              <div class="m-brow"><span style="color:#67e8f9;">分佈 OOD</span><div class="m-btrack"><div class="m-bfill" id="barOod" style="width:100%;background:#22d3ee;"></div></div><span id="txtOod" style="text-align:right;">100%</span></div>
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

  <!-- TAB 2: UNIFIED MISSION ROADMAP + SELF-PERCEPTION + SKILL FSM & GUARD FSM LAMPS -->
  <div class="panel" id="p-tree" style="padding:8px;">
    <!-- Unified Mission Roadmap & S2 Intent Progress -->
    <div class="rm-card">
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;">
        <span class="ac-mode" id="acMode">🗺️ V3.3 任務路線圖 & S2 意識</span>
        <span class="ac-goal" id="acGoal" style="font-size:11.5px;">🎯 目標：-</span>
        <span class="pill mono" id="v3Stage6Summary" style="margin-left:auto;color:#fde047;font-size:10.5px;">階段 1/6 • 0%</span>
      </div>

      <!-- Self-Perception Location Banner -->
      <div class="rm-self mono" id="rmSelfBanner">
        <span style="color:#38bdf8;font-weight:900;">📍 自我感知：</span>
        <span id="rmSelfState" style="color:#fde047;font-weight:800;">辨識中</span>
        <span id="rmSelfSpeed" style="color:#67e8f9;">速度 0.00</span>
        <span id="rmSelfOwner" style="color:#94a3b8;">控制權: 待命</span>
        <a href="/api/v3/fsm_lamps" target="_blank" style="margin-left:auto;color:#818cf8;text-decoration:none;font-size:10px;border:1px solid #312e81;padding:2px 6px;border-radius:5px;background:#0f172a;">🔍 API /api/v3/fsm_lamps</a>
      </div>

      <div class="v3-stage6-track"><div class="v3-stage6-fill" id="v3Stage6Fill" style="width:16.7%;"></div></div>
      <div class="rm-grid" id="rmStageGrid"></div>

      <div style="display:flex;flex-wrap:wrap;gap:5px;">
        <input id="inGoal" placeholder="輸入目標（如：steal_and_sell_car 或自然語言目標）" style="padding:4px 8px;font-size:11.5px;">
        <button class="ok" style="padding:4px 10px;font-size:11.5px;" onclick="saveMergedGoal()">💾 套用目標</button>
        <button id="bActOnly" onclick="activeOnly=!activeOnly;lastLampsHash='';fetchTabData()" style="padding:4px 9px;font-size:11px;">✨ 僅看亮燈</button>
      </div>
    </div>

    <!-- Skill FSM Live Lamp Board -->
    <div class="lamp-sec">
      <div class="lamp-hd">
        <span style="color:#4ade80;">🧩 Skill FSM 技能狀態機（作用中亮綠燈）</span>
        <span class="mono" id="skillLampSummary" style="font-size:10.5px;color:#94a3b8;">0 亮燈</span>
      </div>
      <div class="lamp-grid" id="skillLampGrid">載入中...</div>
    </div>

    <!-- Guard FSM Live Lamp Board -->
    <div class="lamp-sec">
      <div class="lamp-hd">
        <span style="color:#fb923c;">🛡️ Guard FSM 安全守衛（觸發/攔截亮橘紅燈・武裝亮藍點）</span>
        <span class="mono" id="guardLampSummary" style="font-size:10.5px;color:#94a3b8;">0 觸發</span>
      </div>
      <div class="lamp-grid" id="guardLampGrid">載入中...</div>
    </div>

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
let xpuWindowSec = 5, xpuPaused = false, lastXpuData = null, lastXpuBoxes = [], xpuHoverX = -1;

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

function setTab(t) {
  curTab = t;
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('on', b.dataset.t === t));
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('active', p.id === 'p-' + t));
  syncModelsPoll();
  fetchTabData();
  if (t === 'tree') requestAnimationFrame(drawWires);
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

function renderXpuUI(ct) {
  if (!ct) return;
  lastXpuData = ct;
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

async function fetchXpuData() {
  if (document.hidden || xpuPaused) return;
  try {
    const r = await fetch(`/api/compute_timeline?window=5`, { cache: 'no-store' });
    const ct = await r.json();
    renderXpuUI(ct);
  } catch (_) {}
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

  // 1. Optional translucent Depth & SemSeg blended directly onto live PS5 video
  if (v3OverlayLayers.depth && ovDepthBmp) {
    ctx.save();
    ctx.globalAlpha = 0.24;
    ctx.drawImage(ovDepthBmp, 0, 0, bw, bh);
    ctx.restore();
  }
  if (v3OverlayLayers.sem && ovSemBmp) {
    ctx.save();
    ctx.globalAlpha = 0.22;
    ctx.drawImage(ovSemBmp, 0, 0, bw, bh);
    ctx.restore();
  }

  // 2. Fused Bearing / Compass / Road-Center / Traj5 / Depth Clearance Arc / Detections
  if (v3OverlayLayers.nav) {
    const cx = bw * 0.5;
    const lcr = d.depthClearanceLCR || [0.85, 0.85, 0.85];
    const rcx = Math.max(-1, Math.min(1, Number(d.roadCenterX || 0)));
    const navSteer = Math.max(-1, Math.min(1, Number(d.navSteerAux || 0)));
    const hasGps = !!d.hasGpsAux;

    // 2a. Top-Center Fused Heading & Compass Bearing Bar
    const compW = Math.min(340, bw * 0.44);
    const compY = 14;
    ctx.fillStyle = 'rgba(7,12,23,0.62)';
    ctx.strokeStyle = 'rgba(56,189,248,0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(cx - compW / 2, compY, compW, 28, 7);
    ctx.fill(); ctx.stroke();

    // Bearing ticks + center reference
    ctx.strokeStyle = 'rgba(148,163,184,0.45)';
    for (let t = -4; t <= 4; t++) {
      const tx = cx + (t / 4) * (compW * 0.42);
      const thh = (t === 0) ? 10 : 5;
      ctx.beginPath(); ctx.moveTo(tx, compY + 26 - thh); ctx.lineTo(tx, compY + 26); ctx.stroke();
    }
    // Road center marker (purple diamond)
    if (d.hasRoad) {
      const rx = cx + rcx * (compW * 0.42);
      ctx.fillStyle = '#c084fc';
      ctx.beginPath();
      ctx.moveTo(rx, compY + 4); ctx.lineTo(rx + 5, compY + 11); ctx.lineTo(rx, compY + 18); ctx.lineTo(rx - 5, compY + 11);
      ctx.closePath(); ctx.fill();
    }
    // GPS bearing chevron (bright yellow/green arrow)
    const targetX = cx + (hasGps ? navSteer : rcx) * (compW * 0.42);
    ctx.fillStyle = hasGps ? '#facc15' : '#22d3ee';
    ctx.beginPath();
    ctx.moveTo(targetX, compY + 24);
    ctx.lineTo(targetX - 6, compY + 13);
    ctx.lineTo(targetX + 6, compY + 13);
    ctx.closePath(); ctx.fill();
    ctx.font = 'bold 10px ui-monospace,monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#e2e8f0';
    ctx.fillText(hasGps ? `🧭 GPS ${navSteer >= 0 ? '+' : ''}${navSteer.toFixed(2)}` : `🛣️ 路心 ${rcx >= 0 ? '+' : ''}${rcx.toFixed(2)}`, cx - compW / 2 + 8, compY + 17);
    ctx.textAlign = 'right';
    ctx.fillStyle = '#7dd3fc';
    ctx.fillText(`L${Math.round(lcr[0]*100)} C${Math.round(lcr[1]*100)} R${Math.round(lcr[2]*100)}%`, cx + compW / 2 - 8, compY + 17);

    // 2b. Bottom-Center 3-Sector Depth Clearance Fan + Perspective Traj5 Path
    const egoY = bh * 0.92;
    const fanR = Math.min(130, bh * 0.28);
    const zones = [
      { a0: Math.PI * 1.15, a1: Math.PI * 1.38, v: Number(lcr[0] ?? 0.85), lbl: 'L' },
      { a0: Math.PI * 1.39, a1: Math.PI * 1.61, v: Number(lcr[1] ?? 0.85), lbl: 'C' },
      { a0: Math.PI * 1.62, a1: Math.PI * 1.85, v: Number(lcr[2] ?? 0.85), lbl: 'R' }
    ];
    zones.forEach(z => {
      const r = Math.max(24, fanR * Math.max(0.18, Math.min(1, z.v)));
      ctx.beginPath();
      ctx.moveTo(cx, egoY);
      ctx.arc(cx, egoY, r, z.a0, z.a1);
      ctx.closePath();
      ctx.fillStyle = z.v < 0.35 ? 'rgba(239,68,68,0.28)' : (z.v < 0.65 ? 'rgba(245,158,11,0.20)' : 'rgba(34,197,94,0.16)');
      ctx.fill();
      ctx.strokeStyle = clrBarColor(z.v);
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(cx, egoY, r, z.a0, z.a1); ctx.stroke();
    });

    // Perspective Traj5 path projected forward on road
    const traj = Array.isArray(d.traj5) ? d.traj5 : [];
    if (traj.length >= 2) {
      ctx.strokeStyle = 'rgba(34,211,238,0.92)';
      ctx.lineWidth = 3.2;
      ctx.beginPath();
      ctx.moveTo(cx, egoY);
      traj.forEach((pt, idx) => {
        const dx = Array.isArray(pt) ? Number(pt[0] || 0) : 0;
        const dy = Array.isArray(pt) ? Number(pt[1] || (idx + 1) * 0.18) : (idx + 1) * 0.18;
        const tFrac = Math.max(0.1, Math.min(1.0, Math.abs(dy) || ((idx + 1) / traj.length)));
        const px = cx + Math.max(-0.9, Math.min(0.9, dx)) * bw * 0.30;
        const py = egoY - tFrac * bh * 0.38;
        ctx.lineTo(px, py);
      });
      ctx.stroke();
      traj.forEach((pt, idx) => {
        const dx = Array.isArray(pt) ? Number(pt[0] || 0) : 0;
        const dy = Array.isArray(pt) ? Number(pt[1] || (idx + 1) * 0.18) : (idx + 1) * 0.18;
        const tFrac = Math.max(0.1, Math.min(1.0, Math.abs(dy) || ((idx + 1) / traj.length)));
        const px = cx + Math.max(-0.9, Math.min(0.9, dx)) * bw * 0.30;
        const py = egoY - tFrac * bh * 0.38;
        ctx.fillStyle = idx === traj.length - 1 ? '#4ade80' : '#67e8f9';
        ctx.beginPath(); ctx.arc(px, py, idx === traj.length - 1 ? 5 : 3.2, 0, Math.PI * 2); ctx.fill();
      });
    }

    // 2c. Detected Object Bounding Boxes on Live Game Video
    const dets = Array.isArray(d.detections) ? d.detections : [];
    dets.forEach(det => {
      const dw = Math.max(24, Number(det.w || 0.08) * bw);
      const dh = Math.max(20, Number(det.h || 0.08) * bh);
      const bx = Number(det.cx || 0.5) * bw - dw / 2;
      const by = Number(det.cy || 0.5) * bh - dh / 2;
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.strokeRect(bx, by, dw, dh);
      ctx.fillStyle = 'rgba(7,12,23,0.75)';
      ctx.fillRect(bx, Math.max(0, by - 15), Math.min(110, Math.max(58, dw)), 15);
      ctx.fillStyle = '#fde047';
      ctx.font = 'bold 10px ui-monospace,monospace';
      ctx.textAlign = 'left';
      ctx.fillText(`${String(det.label || 'obj').slice(0, 6)} ${Math.round((det.conf || 0) * 100)}%`, bx + 3, Math.max(11, by - 4));
    });

    // 2d. Bottom-Left Compact V3.3 Telemetry Strip
    const spd = Number(d.egoSpeed || 0);
    const risk = Math.round(Number(d.riskProbCal || 0) * 100);
    const hudTxt = `${d.s1StateZh || '-'} | 🏎️ ${spd.toFixed(2)} | ⚠️ Risk ${risk}% | FSM: ${d.fsmOverride || 'IDLE'}`;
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
  v3ConfigState.recording = !!d.recording;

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
  const bRec = document.getElementById('btnV3Record');
  if (bRec) {
    const fCntRec = Number(d.recordedFrames || 0);
    bRec.textContent = v3ConfigState.recording ? `⏹ 停止資料收集 (${fCntRec}幀)` : '⏺ 開始資料收集錄影';
    bRec.className = `v3-ctrl-btn ${v3ConfigState.recording ? 'rec-on' : ''}`;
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

  // V3 5-Step Predicted Trajectory (Traj5)
  const traj = Array.isArray(d.traj5) ? d.traj5 : [];
  if (traj.length >= 2) {
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.moveTo(cx, egoY);
    traj.forEach((pt, idx) => {
      const dx = Array.isArray(pt) ? Number(pt[0] || 0) : 0;
      const dy = Array.isArray(pt) ? Number(pt[1] || (idx + 1) * 0.18) : (idx + 1) * 0.18;
      const px = cx + Math.max(-0.9, Math.min(0.9, dx)) * rw * 0.42;
      const py = egoY - Math.max(0.08, Math.min(1.0, Math.abs(dy) || ((idx + 1) / traj.length))) * maxR * 0.90;
      ctx.lineTo(px, py);
    });
    ctx.stroke();
    traj.forEach((pt, idx) => {
      const dx = Array.isArray(pt) ? Number(pt[0] || 0) : 0;
      const dy = Array.isArray(pt) ? Number(pt[1] || (idx + 1) * 0.18) : (idx + 1) * 0.18;
      const px = cx + Math.max(-0.9, Math.min(0.9, dx)) * rw * 0.42;
      const py = egoY - Math.max(0.08, Math.min(1.0, Math.abs(dy) || ((idx + 1) / traj.length))) * maxR * 0.90;
      ctx.fillStyle = idx === traj.length - 1 ? '#4ade80' : '#67e8f9';
      ctx.beginPath(); ctx.arc(px, py, idx === traj.length - 1 ? 4 : 2.8, 0, Math.PI * 2); ctx.fill();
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

  // Detected Objects (projected into radar space)
  const dets = Array.isArray(d.detections) ? d.detections : [];
  dets.forEach(det => {
    const px = Math.max(14, Math.min(rw - 14, Number(det.cx || 0.5) * rw));
    const py = Math.max(14, Math.min(egoY - 12, Number(det.cy || 0.5) * egoY));
    ctx.fillStyle = '#38bdf8';
    ctx.fillRect(px - 5, py - 4, 10, 8);
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1;
    ctx.strokeRect(px - 5, py - 4, 10, 8);
    ctx.fillStyle = '#fde047';
    ctx.font = 'bold 9px ui-monospace,monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`${String(det.label || 'car').slice(0, 5)} ${Math.round((det.conf || 0) * 100)}%`, px, py - 6);
  });

  // Ego triangle
  ctx.fillStyle = '#22c55e';
  ctx.beginPath();
  ctx.moveTo(cx, egoY - 8); ctx.lineTo(cx - 6, egoY + 5); ctx.lineTo(cx + 6, egoY + 5);
  ctx.closePath(); ctx.fill();
  ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2; ctx.stroke();
  ctx.restore();
}

function renderV22Models(d) {
  if (!d || !d.ok) return;
  lastV22Data = d;
  const isV22 = (d.isV3Mode ?? d.isV22Mode) !== false;
  const v22El = document.getElementById('v22Panel');
  const v1El = document.getElementById('v1Panel');
  if (v22El) v22El.style.display = isV22 ? 'flex' : 'none';
  if (v1El) v1El.style.display = isV22 ? 'none' : 'flex';

  const eb = document.getElementById('mEngineBadge');
  const modelVer = String(d.modelVersion || (d.isV3 !== false ? 'V3.3-FlowWarp-PhysRisk' : 'V3-Legacy'));
  if (eb) eb.textContent = isV22 ? `🧠 ${modelVer}` : '🎛️ V1 混合感知引擎';
  const sp = document.getElementById('mSpeedPill');
  if (sp) {
    const spd = Number(d.egoSpeed || 0);
    const cr = Number(d.closingRateC || 0);
    sp.textContent = `🏎️ 時速 ${spd.toFixed(2)} • 逼近 ${cr >= 0 ? '+' : ''}${cr.toFixed(2)}`;
  }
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
    else { rs.textContent = '⚪ V3 待命中'; rs.style.color = '#94a3b8'; }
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
  if (pq) pq.textContent = `L${Math.round(lcr[0]*100)}/C${Math.round(lcr[1]*100)}/R${Math.round(lcr[2]*100)}% • 路心 ${Number(d.roadCenterX||0)>=0?'+':''}${Number(d.roadCenterX||0).toFixed(2)} • GPS ${d.hasGpsAux ? 'ON' : '無'}`;

  // SemSeg summary
  const ss = document.getElementById('mSemSummary');
  if (ss) ss.textContent = `${d.hasRoad ? '有路' : '無路'} (${Number(d.roadCenterX||0)>=0?'+':''}${Number(d.roadCenterX||0).toFixed(2)}) • 水域 ${Math.round(Number(d.waterFrac||0)*100)}%`;

  // Traj5 + Detections
  const dets = Array.isArray(d.detections) ? d.detections : [];
  const dc = document.getElementById('mDetCnt');
  if (dc) dc.textContent = `偵測 ${dets.length} 件 • 軌跡 ${(d.traj5||[]).length} 點`;
  const tf = document.getElementById('mTrajFoot');
  if (tf) tf.textContent = `路心 ${Number(d.roadCenterX||0)>=0?'+':''}${Number(d.roadCenterX||0).toFixed(2)} • GPS ${d.hasGpsAux ? '導航中(' + Number(d.navSteerAux||0).toFixed(2) + ')' : '無'} • 移動量 ${Number(d.motionEma||0).toFixed(3)}`;
  if (!percRow1Collapsed) drawModelTrajCanvas(d);
  if (v3OverlayOn) drawV3VideoOverlay(d);

  // S1 Top-3 Vertical Column (Highest 3 Probabilities Only)
  const s1q = document.getElementById('mS1Qte');
  if (s1q) {
    const q = d.s1QTE || 'none';
    s1q.textContent = q === 'none' ? 'QTE: 無' : `⚡ QTE: ${q} (${Math.round(Number(d.qteConfidence||0)*100)}%)`;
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
    fsm.textContent = `FSM: ${d.fsmOverride || 'IDLE'}`;
    fsm.style.color = (d.fsmOverride && d.fsmOverride !== 'IDLE' && d.fsmOverride !== 'POLICY') ? '#fbbf24' : '#38bdf8';
  }
  setGaugeBar('barRisk', 'txtRisk', d.riskProbCal, Number(d.riskProbCal||0) > 0.5 ? '#ef4444' : '#f59e0b');
  setGaugeBar('barActConf', 'txtActConf', d.actConf, '#22c55e');
  setGaugeBar('barOod', 'txtOod', d.oodConf, '#22d3ee');
  setGaugeBar('barStuck', 'txtStuck', d.stuckProb, Number(d.stuckProb||0) > 0.5 ? '#f97316' : '#facc15');
  setGaugeBar('barRmse', 'txtRmse', Math.min(1, Number(d.latentRmse||0)), '#a855f7', '', true);
  const txtRmse = document.getElementById('txtRmse');
  if (txtRmse) txtRmse.textContent = Number(d.latentRmse || 0).toFixed(2);
  setGaugeBar('barEgoSpeed', 'txtEgoSpeed', Math.min(1, Number(d.egoSpeed||0)), '#38bdf8', '', true);
  const txtSpd = document.getElementById('txtEgoSpeed');
  if (txtSpd) txtSpd.textContent = Number(d.egoSpeed || 0).toFixed(2);
  const sf = document.getElementById('mSafetyFlags');
  if (sf) {
    const flags = [];
    if (d.safetyBrakeActive) flags.push('<span class="pill" style="background:#7f1d1d;color:#fecaca;">🚨 安全急煞</span>');
    if (d.lowConfCaution) flags.push('<span class="pill" style="background:#78350f;color:#fde68a;">⚠️ 低信心減速</span>');
    if (d.ruleLoopBreaker && d.ruleLoopBreaker.active) flags.push(`<span class="pill" style="background:#581c87;color:#e9d5ff;">🔁 破迴圈 (${esc(d.lastBrokenRule||'')})</span>`);
    const sfHtml = flags.join('');
    if (sf.dataset.h !== sfHtml) { sf.dataset.h = sfHtml; sf.innerHTML = sfHtml; }
  }
  const ex = document.getElementById('mExplainZh');
  if (ex) ex.textContent = d.explanationZh || 'V3 世界模型待命中';

  // Keep zero-leak Depth & SemSeg canvas loops active ONLY when row1 is expanded OR overlay needs them
  v22PreviewsReady = !!(d.hasDepthPreview || d.hasSemSegPreview);
  if (v22PreviewsReady && (!percRow1Collapsed || (v3OverlayOn && (v3OverlayLayers.depth || v3OverlayLayers.sem)))) {
    startV22ImgLoops();
  }
}

let v22PreviewsReady = false;
const v22ImgBusy = {};
const v22ImgTimers = {};
const V22_IMG_TARGET_MS = 90; // ~11 FPS zero-leak fetch+ImageBitmap loop (zero Blink MemoryCache growth!)

function shouldRunV22Canvas(overlaySlot) {
  if (document.hidden || h264PausedByOcclusion || !v22PreviewsReady) return false;
  const needCard = (curTab === 'models' && !percRow1Collapsed);
  const needOverlay = (v3OverlayOn && !videoHidden && ((overlaySlot === 'depth' && v3OverlayLayers.depth) || (overlaySlot === 'sem' && v3OverlayLayers.sem)));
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
        if (curTab === 'models' && !percRow1Collapsed) {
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

async function act(action, extra = {}) {
  try {
    await fetch('/api/action', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action, ...extra }) });
  } catch (_) {}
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
    const isVlmTuningLite = !!(lite.vlmTuningActive || lite.mapSearchRunning);
    document.getElementById('pBranch').textContent = isVlmTuningLite
      ? (lite.mapSearchRunning ? '⚡ 啟動 AI 中（VLM 調適／地圖搜尋）' : '⚡ 啟動 AI 中（VLM 調適中）')
      : (lite.branch || '待命');
    const hpStr = (typeof lite.hpBars === 'number' && lite.hpBars >= 0) ? `HP ${lite.hpBars}/${lite.hpMaxBars}格` : `HP ${lite.hp >= 0 ? lite.hp + '%' : '滿血'}`;
    document.getElementById('pHud').textContent = `${hpStr} • ★${lite.wanted}`;
    document.getElementById('pTx').textContent = '輸出：' + (lite.txSummary || '-');
    document.getElementById('bConn').textContent = lite.connected ? '斷線' : '⚡ 連線';
    document.getElementById('bConn').className = lite.connected ? '' : 'ok';
    document.getElementById('bAi').textContent = lite.aiRunning
      ? '⏹ 停止 AI'
      : (isVlmTuningLite ? '⚡ AI 中（VLM 調適）' : '▶ 啟動 AI');
    document.getElementById('bAi').className = lite.aiRunning ? 'err' : (isVlmTuningLite ? 'on' : 'ok');
    if (!goalsLoaded && lite.enginePreset !== 'local-world-model-v2' && (lite.shortTermGoal || lite.longTermGoal)) {
      const inG = document.getElementById('inGoal');
      if (inG) { inG.value = lite.shortTermGoal || lite.longTermGoal || ''; goalsLoaded = true; }
    }
    if (lite.enginePreset !== 'local-world-model-v2') renderActionChain(lite.actionChain);
    syncLivePad(lite.pad);
    syncVideo();
    syncModelsPoll();
    updateFsdButton();
    if (lite.enginePreset !== 'local-world-model-v2' && !isFsdHudActive()) updateSidePerception(lite.vision, lite.intentTarget, null);
  } catch (_) {}
}

let lastLampsHash = '';
function renderFsmLamps(d) {
  if (!d || !d.ok) return;
  const rm = d.roadmap || {};
  const sp = d.selfPerception || {};
  const mf = d.minimalFSM || {};

  const acM = document.getElementById('acMode');
  const acG = document.getElementById('acGoal');
  const sum = document.getElementById('v3Stage6Summary');
  const fill = document.getElementById('v3Stage6Fill');
  if (acM) acM.textContent = `🗺️ ${d.modelVersion || 'V3.3'} 任務路線圖 & S2 意識`;
  if (acG) acG.textContent = `🎯 ${rm.goal || '-'}`;
  if (sum) sum.textContent = `階段 ${rm.currentStageNum || 1}/${rm.totalStages || 6} (${rm.currentStageTitleZh || '-'}) • ${rm.progressPct || 0}% • 倒退 ${rm.stageRegressionCount || 0} 次`;
  if (fill) fill.style.width = `${rm.progressPct || 0}%`;

  const inG = document.getElementById('inGoal');
  if (inG && !goalsLoaded && rm.goal && rm.goal !== '-') { inG.value = rm.goal; goalsLoaded = true; }

  // Self-Perception Location Banner
  const ownerMap = {
    human_takeover: '🎮 實體手把接管',
    minimal_fsm: `🧩 JS Skill (${mf.entrySkill || '-'})`,
    v3_policy: '⚡ V3 策略主控',
    idle: '⚪ 待命中'
  };
  const sEl = document.getElementById('rmSelfState');
  const spdEl = document.getElementById('rmSelfSpeed');
  const ownEl = document.getElementById('rmSelfOwner');
  if (sEl) sEl.textContent = `${sp.s1StateZh || '❓ 辨識中'}${sp.qte && sp.qte !== 'none' ? ' • ⚡QTE:' + sp.qte : ''}`;
  if (spdEl) spdEl.textContent = `🏎️ 時速 ${Number(sp.egoSpeed || 0).toFixed(2)} • GPS ${sp.hasGpsAux ? 'ON(' + Number(sp.navSteerAux || 0).toFixed(2) + ')' : '無'}`;
  if (ownEl) ownEl.textContent = `主控: ${ownerMap[d.controlOwner] || d.controlOwner || '待命'}`;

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

  // Skill FSM Lamp Board
  const skills = d.skillFsmLamps || [];
  const litSkillCnt = skills.filter(x => x.lit).length;
  const sSum = document.getElementById('skillLampSummary');
  if (sSum) sSum.textContent = `${litSkillCnt}/${skills.length} 亮燈 • JS FSM: ${mf.active ? ('⚡ ON (' + (mf.entrySkill || '-') + ')') : ('⚪ 待機 (' + (mf.entrySkill || '未掛載') + ')')}`;
  const sGrid = document.getElementById('skillLampGrid');
  if (sGrid) {
    const shown = activeOnly ? skills.filter(x => x.lit || x.loaded) : skills;
    const list = shown.length ? shown : skills.slice(0, 2);
    const sHtml = list.map(x => {
      const cls = x.lit ? 'lamp-card lit' : (x.loaded ? 'lamp-card armed' : 'lamp-card');
      const kindTag = x.kind === 'js_skill' ? 'JS' : 'S0';
      return `<div class="${cls}" title="${esc(x.id)}">
        <div class="lamp-top"><span class="lamp-dot"></span><span class="mono" style="font-size:9px;color:#94a3b8;">[${kindTag}]</span><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(x.title)}</span></div>
        <div class="lamp-sub">${esc(x.status || '-')}</div>
      </div>`;
    }).join('');
    if (sGrid.dataset.h !== sHtml) { sGrid.dataset.h = sHtml; sGrid.innerHTML = sHtml; }
  }

  // Guard FSM Lamp Board
  const guards = d.guardFsmLamps || [];
  const trigCnt = guards.filter(x => x.triggered).length;
  const armedCnt = guards.filter(x => x.armed).length;
  const gSum = document.getElementById('guardLampSummary');
  if (gSum) gSum.textContent = `${trigCnt} 觸發攔截 • ${armedCnt}/${guards.length} 武裝監控`;
  const gGrid = document.getElementById('guardLampGrid');
  if (gGrid) {
    const shown = activeOnly ? guards.filter(x => x.triggered || x.lit) : guards;
    const list = shown.length ? shown : guards.slice(0, 4);
    const gHtml = list.map(x => {
      const isDanger = x.triggered && (x.kind === 'static_guard' || x.id === 'guard_safety_brake');
      const cls = isDanger ? 'lamp-card danger' : (x.triggered ? 'lamp-card trig' : (x.lit ? 'lamp-card lit' : (x.armed ? 'lamp-card armed' : 'lamp-card')));
      const kindTag = x.kind === 'static_guard' ? 'JS守衛' : (x.kind === 'v3_safety' ? 'V3安全' : '規則');
      return `<div class="${cls}" title="${esc(x.id)}">
        <div class="lamp-top"><span class="lamp-dot"></span><span class="mono" style="font-size:9px;color:#94a3b8;">[${kindTag}]</span><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(x.title)}</span></div>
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
syncPercOverlayUI();
syncModelsPoll();
pollLite();
fetchTabData();
setInterval(pollLite, 1000);
setInterval(fetchTabData, 1000);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
