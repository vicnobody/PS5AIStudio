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
import json
import os
import struct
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

app = FastAPI(title="PS5 AI Studio Gateway")
app.add_middleware(GZipMiddleware, minimum_size=512)

_client: Optional[httpx.AsyncClient] = None
_cache_lock = asyncio.Lock()
_cached_raw: Dict[str, Any] = {}
_cached_ts: float = 0.0
_poller_task: Optional[asyncio.Task] = None


def _build_lite(d: Dict[str, Any]) -> Dict[str, Any]:
    tree = d.get("tree") or {}
    s1 = tree.get("s1") or {}
    s4 = tree.get("s4") or {}
    s5 = tree.get("s5") or {}
    tc = d.get("tuningCurriculum") or {}
    ac = d.get("actionChain") or {}
    return {
        "ok": bool(d),
        "ts": round(_cached_ts, 2),
        "connected": bool(d.get("connected", False)),
        "connecting": bool(d.get("connecting", False)),
        "webLiveEnabled": bool(d.get("webLiveEnabled", True)),
        "aiRunning": bool(d.get("aiRunning", False)),
        "liveControl": bool(d.get("liveControl", False)),
        "fsdHudEnabled": bool(d.get("fsdHudEnabled", False)),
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


def _build_tree(d: Dict[str, Any]) -> Dict[str, Any]:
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
    return {"activeRoute": d.get("activeRoute", "-"), "nodes": nodes}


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
    global _cached_raw, _cached_ts
    while True:
        try:
            assert _client is not None
            r = await _client.get(f"{UPSTREAM}/api/status", timeout=2.5)
            if r.status_code == 200:
                data = r.json()
                async with _cache_lock:
                    _cached_raw = data
                    _cached_ts = time.time()
        except Exception:
            pass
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
        payload = _build_tree(_cached_raw)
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


@app.get("/api/depth.jpg")
async def api_depth_jpg() -> Response:
    assert _client is not None
    try:
        r = await _client.get(f"{UPSTREAM}/api/depth.jpg", timeout=1.5)
        return Response(
            content=r.content,
            status_code=r.status_code,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )
    except Exception:
        return Response(content=b"", status_code=204, media_type="image/jpeg")


@app.get("/api/status")
async def api_status_compat() -> JSONResponse:
    async with _cache_lock:
        payload = _build_lite(_cached_raw)
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.post("/api/action")
async def api_action(request: Request) -> Response:
    body = await request.body()
    assert _client is not None
    try:
        r = await _client.post(
            f"{UPSTREAM}/api/action",
            content=body,
            headers={"Content-Type": "application/json"},
            timeout=5.0,
        )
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
    await ws.accept()
    assert _client is not None
    req = _client.build_request("GET", f"{UPSTREAM}/api/stream.h264")
    upstream_resp = None
    try:
        upstream_resp = await _client.send(req, stream=True)
        if upstream_resp.status_code != 200:
            await ws.close(code=1011)
            return
        codec = upstream_resp.headers.get("X-H264-Codec", "avc1.4d4020")
        await ws.send_text(json.dumps({"codec": codec}))

        buf = bytearray()
        async for chunk in upstream_resp.aiter_bytes(chunk_size=16384):
            if not chunk:
                continue
            buf.extend(chunk)
            off = 0
            n = len(buf)
            while n - off >= 5:
                ln = struct.unpack_from(">I", buf, off + 1)[0]
                if ln == 0 or ln > 4_000_000:
                    return
                if n - off < 5 + ln:
                    break
                await ws.send_bytes(bytes([buf[off]]) + bytes(buf[off + 5 : off + 5 + ln]))
                off += 5 + ln
            if off > 0:
                del buf[:off]
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        if upstream_resp is not None:
            await upstream_resp.aclose()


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
  display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:6px;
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
  .wrap{padding:8px 8px calc(76px + env(safe-area-inset-bottom));}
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

/* Complete Authentic DualSense Remote Controller */
.ds-pad{background:linear-gradient(180deg,#121b2e,#0b1220);border:1px solid #263756;border-radius:16px;padding:12px;display:flex;flex-direction:column;gap:10px;transition:opacity .18s;user-select:none;-webkit-user-select:none;}
.ds-pad.locked{opacity:.38;pointer-events:none;}
.ds-shoulders{display:grid;grid-template-columns:1fr 1fr 1.6fr 1fr 1fr;gap:6px;align-items:stretch;}
.ds-btn{display:flex;align-items:center;justify-content:center;flex-direction:column;gap:1px;padding:10px 6px;font-size:12.5px;font-weight:800;color:#e2e8f0;background:#1a253b;border:1px solid #32466a;border-radius:10px;touch-action:none;cursor:pointer;transition:transform .08s,background .1s,border-color .1s,box-shadow .1s;}
.ds-btn small{font-size:9px;font-weight:700;color:#94a3b8;}
.ds-btn.trig{border-radius:12px 12px 6px 6px;background:#1e293b;}
.ds-btn.touchpad{background:linear-gradient(180deg,#1b2842,#121c30);border:1.5px solid #3b527a;font-size:11px;letter-spacing:.4px;}
.ds-btn.holding{background:#2563eb;border-color:var(--cyan);color:#fff;box-shadow:0 0 10px rgba(34,211,238,.55);transform:scale(.95);}
.ds-btn.live-on:not(.holding){background:rgba(34,197,94,.28);border-color:#4ade80;box-shadow:0 0 8px rgba(74,222,128,.45);}
.ds-main{display:grid;grid-template-columns:minmax(0,1fr) minmax(112px,.72fr) minmax(0,1fr);gap:10px;align-items:center;}
.ds-dpad,.ds-face{display:grid;grid-template-columns:repeat(3,1fr);grid-template-rows:repeat(3,44px);gap:4px;max-width:172px;width:100%;margin:0 auto;}
.ds-dpad .ds-btn{padding:0;font-size:15px;border-radius:8px;}
.ds-face .ds-btn{padding:0;font-size:17px;border-radius:999px;}
.ds-dpad-mid{background:#0f172a;border:1px solid #1e2d48;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:9px;color:#475569;font-weight:800;}
.ds-center-col{display:flex;flex-direction:column;gap:6px;align-items:stretch;}
.ds-sys-row{display:grid;grid-template-columns:1fr 1fr;gap:6px;}
.ds-btn.ps-home{border-radius:999px;padding:8px 10px;font-size:12px;background:#17223a;border-color:#60a5fa;color:#93c5fd;}
.ds-sticks{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding-top:6px;border-top:1px dashed #243554;}
.ds-stick-wrap{display:flex;flex-direction:column;align-items:center;gap:6px;}
.ds-stick-zone{width:118px;height:118px;border-radius:999px;position:relative;background:radial-gradient(circle,#17233b 0%,#0b1220 75%);border:2px solid #32466a;touch-action:none;cursor:grab;box-shadow:inset 0 0 18px rgba(0,0,0,.6);}
.ds-stick-zone.active{border-color:var(--cyan);box-shadow:0 0 12px rgba(34,211,238,.35),inset 0 0 18px rgba(0,0,0,.6);}
.ds-stick-ch,.ds-stick-cv{position:absolute;background:rgba(148,163,184,.16);pointer-events:none;}
.ds-stick-ch{left:10px;right:10px;top:50%;height:1px;}
.ds-stick-cv{top:10px;bottom:10px;left:50%;width:1px;}
.ds-stick-knob{position:absolute;left:50%;top:50%;width:42px;height:42px;margin:-21px 0 0 -21px;border-radius:999px;pointer-events:none;background:radial-gradient(circle at 35% 30%,#475569,#1e293b);border:2px solid #94a3b8;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:900;color:#f8fafc;box-shadow:0 4px 10px rgba(0,0,0,.55);}
.ds-stick-zone.active .ds-stick-knob{border-color:var(--cyan);background:radial-gradient(circle at 35% 30%,#2563eb,#1e3a8a);}
.ds-stick-bar{display:flex;align-items:center;gap:6px;justify-content:center;}
@media(max-width:640px){
  .ds-shoulders{grid-template-columns:repeat(2,1fr);}
  .ds-btn.touchpad{grid-column:1 / -1;order:3;}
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
</style>
</head>
<body>
<div class="wrap">
  <div class="bar">
    <span class="pill" id="pConn">⚪ 連線中</span>
    <span class="pill mono" id="pFps">0 FPS</span>
    <span class="pill" id="pBranch">待命</span>
    <span class="pill mono" id="pHud">HP - • ★0</span>
    <div class="spacer"></div>
    <button id="bFsd" onclick="toggleFsdHud()">🗺️ 環境模擬</button>
    <button id="bAr" onclick="toggleVideoAr()">🎨 畫面疊層</button>
    <button id="bMode" class="on" onclick="toggleMode()">⚡ H.264 60fps</button>
    <button id="bVis" onclick="toggleVideo()">👁 隱藏畫面</button>
    <button id="bConn" class="ok" onclick="act(lite.connected?'disconnect':'connect')">⚡ 連線</button>
    <button id="bAi" onclick="act(lite.aiRunning?'stop_ai':'start_ai')">▶ AI</button>
  </div>

  <nav class="tabs" aria-label="主導覽列">
    <button class="tab on" data-t="tree" onclick="setTab('tree')"><span class="tico">🌳</span><span class="tlbl">決策樹</span></button>
    <button class="tab" data-t="chain" onclick="setTab('chain')"><span class="tico">🧭</span><span class="tlbl">意圖鏈</span></button>
    <button class="tab" data-t="xpu" onclick="setTab('xpu')"><span class="tico">⚡</span><span class="tlbl">xPU佔用</span></button>
    <button class="tab" data-t="pad" onclick="setTab('pad')"><span class="tico">🎮</span><span class="tlbl">手把</span></button>
    <button class="tab" data-t="tuning" onclick="setTab('tuning')"><span class="tico">🧪</span><span class="tlbl">AI調適</span></button>
    <button class="tab" data-t="tl" onclick="setTab('tl')"><span class="tico">📜</span><span class="tlbl">時間軸</span></button>
  </nav>

  <div class="hero-grid">
    <div class="media-col">
      <div class="vbox" id="vbox">
        <span class="vbadge" id="vBadge">連線串流中...</span>
        <canvas id="cVideo"></canvas>
        <img id="iVideo" alt="PS5">
        <canvas id="cFsdHud"></canvas>
      </div>

      <!-- Full-width BEV Map (±3m @ 25cm/cell | 12m Memory | Road=Blank, Water=LtBlue, Obs=Red, Objects Overwrite, Green Nav, Bottom Control Sliders) -->
      <div class="full-card" id="bevCard">
        <div class="fc-hd">
          <div style="display:flex;align-items:center;gap:6px;">
            <span class="sp-tag" style="background:#22c55e;color:#052e16;margin-right:0;">🟩 BEV ±3m (25cm/格)</span>
            <b id="spGyro" style="color:#e0f2fe;">🧭 0°</b>
            <span class="mono" id="spFsdInfo" style="color:#34d399;font-size:10.5px;">記憶 12m • 待命</span>
          </div>
          <div class="bev-legend" id="bevLegend">
            <span class="bev-pill" id="hlRoad" onclick="toggleBevLayer('road')" style="border-color:#60a5fa;color:#bae6fd;"><span class="bev-dot" style="background:#60c8ff;"></span>🌊 水</span>
            <span class="bev-pill" id="hlObs" onclick="toggleBevLayer('obs')" style="border-color:#ef4444;color:#fecaca;"><span class="bev-dot" style="background:#ef4444;"></span>🟥 障礙 <b id="cntObs">0</b></span>
            <span class="bev-pill" id="hlCar" onclick="toggleBevLayer('car')" style="border-color:#38bdf8;color:#7dd3fc;"><span class="bev-dot" style="background:#38bdf8;"></span>🚗 車 <b id="cntCar">0</b></span>
            <span class="bev-pill" id="hlPerson" onclick="toggleBevLayer('person')" style="border-color:#facc15;color:#fef08a;"><span class="bev-dot" style="background:#facc15;border-radius:999px;"></span>🚶 人/警 <b id="cntPerson">0</b></span>
          </div>
        </div>
        <canvas id="cSideBev" style="width:100%;height:300px;border-radius:8px;background:#0b0f17;border:1px solid #1e293b;display:block;"></canvas>
        <!-- Bottom Driving Control Signal Sliders Bar (轉向左右 / 油門 / 煞車 / 轉向重合度) -->
        <div id="bevControlSliders" style="display:grid;grid-template-columns:1.35fr 1fr 1fr 0.9fr;gap:10px;margin-top:8px;padding:8px 10px;border-radius:8px;background:#0b1220;border:1px solid #1e293b;font-family:ui-monospace,monospace;">
          <div>
            <div style="display:flex;justify-content:space-between;font-size:10.5px;color:#e2e8f0;margin-bottom:4px;"><span>轉向 L ◄─|─► R</span><b id="slSteerVal" style="color:#38bdf8;">+0.00</b></div>
            <div style="position:relative;height:12px;background:#1e293b;border-radius:999px;overflow:hidden;">
              <div style="position:absolute;left:50%;top:0;bottom:0;width:2px;background:#94a3b8;transform:translateX(-1px);"></div>
              <div id="slSteerFill" style="position:absolute;top:2px;bottom:2px;left:50%;width:0%;background:#38bdf8;border-radius:999px;"></div>
              <div id="slSteerThumb" style="position:absolute;top:1px;left:50%;width:10px;height:10px;background:#fff;border-radius:999px;transform:translateX(-5px);"></div>
            </div>
          </div>
          <div>
            <div style="display:flex;justify-content:space-between;font-size:10.5px;color:#86efac;margin-bottom:4px;"><span>油門 (R2)</span><b id="slThrVal">0%</b></div>
            <div style="position:relative;height:12px;background:#1e293b;border-radius:999px;overflow:hidden;">
              <div id="slThrFill" style="height:100%;width:0%;background:#22c55e;border-radius:999px;"></div>
            </div>
          </div>
          <div>
            <div style="display:flex;justify-content:space-between;font-size:10.5px;color:#fca5a5;margin-bottom:4px;"><span>煞車 (L2)</span><b id="slBrkVal">0%</b></div>
            <div style="position:relative;height:12px;background:#1e293b;border-radius:999px;overflow:hidden;">
              <div id="slBrkFill" style="height:100%;width:0%;background:#ef4444;border-radius:999px;"></div>
            </div>
          </div>
          <div>
            <div style="display:flex;justify-content:space-between;font-size:10.5px;color:#4ade80;margin-bottom:4px;"><span>轉向↔目標</span><b id="slAlignVal">100%</b></div>
            <div style="position:relative;height:12px;background:#1e293b;border-radius:999px;overflow:hidden;">
              <div id="slAlignFill" style="height:100%;width:100%;background:#22ff66;border-radius:999px;"></div>
            </div>
          </div>
        </div>
      </div>

      <!-- Full-width Depth 4Hz+GPU (Exact same width as Game Video!) -->
      <div class="full-card" id="depthCard">
        <div class="fc-hd">
          <div style="display:flex;align-items:center;gap:6px;">
            <span class="sp-tag" style="background:#34d399;margin-right:0;">🧱 Depth 4Hz+GPU</span>
            <span class="mono" id="depthFpsBadge" style="color:#34d399;font-size:10.5px;font-weight:800;">-- FPS</span>
            <span class="mono" style="color:#94a3b8;font-size:10.5px;">4Hz ANE 錨點 ＋ Metal GPU 60fps 融合補幀</span>
          </div>
          <button id="btnToggleDepth" onclick="toggleWebDepth()" style="padding:2px 8px;font-size:10.5px;">關</button>
        </div>
        <div class="depth-full-box">
          <img id="iDepth" alt="Depth 4Hz+GPU" style="width:100%;height:100%;object-fit:contain;display:none;">
          <span id="depthPlaceholder" class="mono" style="color:#64748b;font-size:11px;">🧱 等待 Depth 4Hz+GPU...</span>
        </div>
      </div>
    </div>

    <div class="side-perc" id="sidePerc">
      <div class="sp-hd"><span>🎛️ ANE 視覺感知輸出 (CLIP / ViT / 目標鎖定)</span><span class="mono" id="spLat" style="color:var(--mut);">-</span></div>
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
          <div><span class="sp-tag" style="background:#facc15;">🎯 目標</span><b id="spTarget" style="color:#f472b6;">未鎖定（畫面出現意圖物件時自動連線）</b></div>
        </div>
      </div>
    </div>
  </div>

  <!-- ALWAYS-VISIBLE LIVE GOAL -> INTENT ACTION CHAIN & PIPELINE STATUS -->
  <div class="ac-card" id="acCard">
    <div class="ac-head">
      <span class="ac-mode" id="acMode">🧭 動作鏈載入中</span>
      <span class="ac-goal" id="acGoal">🎯 目標：-</span>
      <span class="pill mono" id="acStep" style="margin-left:auto;color:#facc15;">步進 -/-</span>
      <button style="padding:3px 8px;font-size:11px;" onclick="setTab('chain')">🧭 切換除錯</button>
    </div>
    <div class="ac-steps" id="acSteps"></div>
    <div class="ac-pipe" id="acPipe"></div>
    <div class="ac-flash" id="acFlash"><span class="mono" style="color:var(--orange);font-weight:800;">🔄 最新意圖切換：</span><span class="mono" style="color:#94a3b8;">等待連線...</span></div>
  </div>

  <!-- TAB 1: VERTICAL DECISION TREE -->
  <div class="panel active" id="p-tree">
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:6px;margin-bottom:8px;">
      <span class="mono" id="treeRoute" style="color:var(--acc)">路由：-</span>
      <div style="display:flex;flex-wrap:wrap;gap:5px;">
        <button id="bActOnly" class="on" onclick="activeOnly=!activeOnly;lastTreeHash='';fetchTabData()">✨ 只看啟用節點</button>
        <button id="bCompact" onclick="toggleCompact()">📐 緊湊視圖</button>
        <button id="bWires" class="on" onclick="cycleWires()">🔌 動態連線: 啟用</button>
      </div>
    </div>
    <div class="tree-vp" id="gwTreeVp">
      <svg id="gwTreeSvg"></svg>
      <div id="treeList" class="tree-vflow">載入中...</div>
    </div>
    <div class="insp" id="gwInsp">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
        <strong id="gwInspTitle" style="color:var(--cyan);font-size:12.5px;">節點細節</strong>
        <button style="padding:2px 8px;font-size:11px;" onclick="selNodeId=null;renderTreeDOM()">✕ 關閉</button>
      </div>
      <div class="insp-grid">
        <div class="insp-box"><div class="insp-lbl">📥 輸入 (Input)</div><div class="insp-sc mono" id="gwInspIn">-</div></div>
        <div class="insp-box"><div class="insp-lbl">📤 輸出 (Output)</div><div class="insp-sc mono" id="gwInspOut">-</div></div>
        <div class="insp-box"><div class="insp-lbl">🔀 接續節點 (Next Nodes)</div><div class="insp-sc" id="gwInspNext">-</div></div>
      </div>
    </div>
  </div>

  <!-- TAB 2: GOAL EDITOR + INTENT TRANSITION CAUSAL DEBUG -->
  <div class="panel" id="p-chain">
    <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px;">
      <input id="inLT" placeholder="長期目標">
      <input id="inST" placeholder="短期目標">
      <button class="ok" onclick="saveGoals()">💾 套用目標</button>
    </div>
    <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-bottom:7px;">
      <strong style="color:var(--cyan);font-size:12.5px;">🧭 即時意圖與動作切換因果紀錄</strong>
      <span class="pill mono" id="itCnt" style="color:var(--cyan)">0 筆</span>
      <div style="display:flex;gap:4px;margin-left:auto;">
        <button class="on" id="itFAll" onclick="setItFilter('all')">全部</button>
        <button id="itFMajor" onclick="setItFilter('major')">僅意圖/大類切換</button>
        <button id="itFS005" onclick="setItFilter('s005')">僅搶佔/看門狗</button>
      </div>
    </div>
    <div class="mono" id="itPath" style="color:var(--mut);font-size:10.5px;margin-bottom:6px;word-break:break-all;"></div>
    <div id="itList" style="max-height:420px;overflow-y:auto;">載入中...</div>
  </div>

  <!-- TAB 3: 60-FRAME STACKED WORKLOAD (1s/5s/10s/1m) + DYNAMIC MEMORY COMPOSITION -->
  <div class="panel" id="p-xpu">
    <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-bottom:8px;">
      <strong style="color:var(--cyan);font-size:12.5px;">⚡ xPU 60 幀平均 Workload 堆疊佔比（1s / 5s / 10s / 1m）＋ 記憶體組成</strong>
      <span class="pill mono" id="xpuAlertPill" style="color:#4ade80;">幀距 -ms • UI -ms • H264 -ms</span>
      <button id="bXpuPause" style="margin-left:auto;" onclick="toggleXpuPause()">⏸ 暫停</button>
    </div>

    <div class="mono" id="xpuHover" style="margin-bottom:8px;padding:6px 9px;border-radius:8px;background:#0a111f;border:1px solid #1e2d48;font-size:11px;color:#fde047;min-height:30px;display:flex;align-items:center;">滑鼠移到或點擊任一色塊，可檢視該任務每 60 幀 (1s) 佔比、單幀耗時或記憶體組成</div>

    <!-- 3 Hardware Cards: CPU / GPU / ANE each comparing 1s, 5s, 10s, 1m 60-frame stacked workload bars -->
    <div class="stk-grid" id="xpuStackedGrid"></div>

    <!-- Dynamic Stacked Memory Composition Bar -->
    <div class="mem-card" id="xpuMemCard">
      <div class="stk-hd">
        <span style="color:#fb923c;">🧠 MEM 動態記憶體組成堆疊圖</span>
        <span class="mono" id="xpuMemTotal" style="color:#fde047;">AI 總計 - / 系統 - GB</span>
      </div>
      <div class="mem-bar" id="xpuMemBar"></div>
      <div class="mem-legend mono" id="xpuMemLegend">載入中...</div>
    </div>

    <!-- Detailed Per-Task Breakdown Table & Optional Time-Axis Trace -->
    <details style="margin-top:6px;">
      <summary class="mono" style="cursor:pointer;color:var(--acc);font-weight:700;padding:4px 2px;">📊 展開 Perfetto 逐時段任務塊時間軸與詳細耗時表</summary>
      <div style="display:flex;flex-wrap:wrap;gap:4px;margin:8px 0 6px;">
        <button class="xpu-w" data-w="2" onclick="setXpuWin(2)">2s 逐幀</button>
        <button class="xpu-w" data-w="5" onclick="setXpuWin(5)">5s</button>
        <button class="xpu-w on" data-w="10" onclick="setXpuWin(10)">10s</button>
        <button class="xpu-w" data-w="30" onclick="setXpuWin(30)">30s</button>
        <button class="xpu-w" data-w="60" onclick="setXpuWin(60)">60s</button>
        <button class="xpu-w" data-w="120" onclick="setXpuWin(120)">2m</button>
        <button class="xpu-w" data-w="600" onclick="setXpuWin(600)">10m</button>
      </div>
      <canvas id="xpuCanvas" style="width:100%;height:260px;display:block;border-radius:9px;background:#070b14;border:1px solid #1e2d48;cursor:crosshair;touch-action:none;"></canvas>
      <div style="overflow-x:auto;">
        <table class="xpu-tbl mono">
          <thead><tr><th>泳道</th><th>Workload 任務</th><th>說明</th><th>次數</th><th>平均</th><th>最大</th><th>累計</th><th>佔比</th></tr></thead>
          <tbody id="xpuTaskBody"><tr><td colspan="8" style="color:var(--mut)">載入中...</td></tr></tbody>
        </table>
      </div>
    </details>
  </div>

  <!-- TAB 4: FULL AUTHENTIC DUALSENSE REMOTE CONTROLLER -->
  <div class="panel" id="p-pad">
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;flex-wrap:wrap;">
      <button id="bLock" onclick="togglePadLock()">🔒 手把已鎖定（點此解鎖）</button>
      <button onclick="releaseAllPad()">⏹ 全部放開</button>
      <span class="mono" id="pTx" style="color:var(--mut)">輸出：-</span>
    </div>
    <div class="ds-pad locked" id="padArea">
      <div class="ds-shoulders">
        <button class="ds-btn trig" data-key="l2">L2<small>煞車/瞄準</small></button>
        <button class="ds-btn" data-key="l1">L1<small>武器輪</small></button>
        <button class="ds-btn touchpad" data-key="touchpad">TOUCHPAD<small>視角 / 互動選單</small></button>
        <button class="ds-btn" data-key="r1">R1<small>掩體/手煞</small></button>
        <button class="ds-btn trig" data-key="r2">R2<small>油門/射擊</small></button>
      </div>

      <div class="ds-main">
        <div class="ds-dpad">
          <div></div><button class="ds-btn" data-key="dpad_up">▲</button><div></div>
          <button class="ds-btn" data-key="dpad_left">◀</button>
          <div class="ds-dpad-mid">D-PAD</div>
          <button class="ds-btn" data-key="dpad_right">▶</button>
          <div></div><button class="ds-btn" data-key="dpad_down">▼</button><div></div>
        </div>

        <div class="ds-center-col">
          <div class="ds-sys-row">
            <button class="ds-btn" data-key="share" style="padding:7px 4px;font-size:10.5px;">CREATE<small>截圖/錄影</small></button>
            <button class="ds-btn" data-key="options" style="padding:7px 4px;font-size:10.5px;">OPTIONS<small>地圖/選單</small></button>
          </div>
          <button class="ds-btn ps-home" data-key="ps">PS 主頁鍵</button>
          <button class="ds-btn" data-key="focus" style="padding:6px 4px;font-size:10.5px;border-color:#a855f7;color:#d8b4fe;">L3+R3 專注</button>
        </div>

        <div class="ds-face">
          <div></div><button class="ds-btn" data-key="triangle" style="color:#4ade80;border-color:rgba(74,222,128,.45);">△</button><div></div>
          <button class="ds-btn" data-key="square" style="color:#f472b6;border-color:rgba(244,114,182,.45);">□</button>
          <div class="ds-dpad-mid" style="border-radius:999px;">BTN</div>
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
            <button class="ds-btn" data-key="l3" style="padding:5px 12px;font-size:11px;">L3 壓下</button>
            <span class="mono" id="stickReadL" style="font-size:10px;color:var(--mut);min-width:78px;text-align:center;">中立</span>
          </div>
        </div>
        <div class="ds-stick-wrap">
          <div class="ds-stick-zone" id="stickZoneR">
            <div class="ds-stick-ch"></div><div class="ds-stick-cv"></div>
            <div class="ds-stick-knob" id="stickKnobR">R</div>
          </div>
          <div class="ds-stick-bar">
            <button class="ds-btn" data-key="r3" style="padding:5px 12px;font-size:11px;">R3 壓下</button>
            <span class="mono" id="stickReadR" style="font-size:10px;color:var(--mut);min-width:78px;text-align:center;">中立</span>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 4: AI TUNING -->
  <div class="panel" id="p-tuning">
    <div class="mono" id="tuneMeta" style="margin-bottom:8px;color:var(--acc)">載入中...</div>
    <div id="tuneHist"></div>
  </div>

  <!-- TAB 5: TIMELINE -->
  <div class="panel" id="p-tl">
    <div id="tlList" class="mono">載入中...</div>
  </div>
</div>

<script>
let lite = {};
let curTab = 'tree';
let streamMode = (typeof VideoDecoder === 'function' && typeof EncodedVideoChunk === 'function') ? 'h264' : 'mjpg';
let videoHidden = false;
let padUnlocked = false;
let activeOnly = true;
let treeCompact = false;
let wireMode = 'active';
let selNodeId = null;
let lastTreeData = null;
let lastNodesById = {};
let itFilter = 'all';
let lastChainData = null;
let lastFlashSig = '';
let goalsLoaded = false;
let lastTreeHash = '', lastChainHash = '', lastTuneHash = '', lastTlHash = '';
let xpuWindowSec = 10, xpuPaused = false, lastXpuData = null, lastXpuBoxes = [], xpuHoverX = -1;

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
  const wins = ct.windows || ['1s', '5s', '10s', '1m'];
  const grid = document.getElementById('xpuStackedGrid');
  if (grid) {
    const laneMeta = [
      { key:'CPU', title:'CPU 處理器 (60f 堆疊)', tint:'#22d3ee' },
      { key:'GPU', title:'GPU Metal (60f 堆疊)', tint:'#4ade80' },
      { key:'ANE', title:'ANE 神經引擎 (60f 堆疊)', tint:'#a855f7' }
    ];
    const html = laneMeta.map(lm => {
      const rows = wins.map(w => {
        const entry = (stacked[w] && stacked[w][lm.key]) ? stacked[w][lm.key] : { totalPct: 0, totalMsPer60f: 0, segments: [] };
        const tot = Number(entry.totalPct || 0);
        const scaleMax = Math.max(100, tot);
        const segs = (entry.segments || []).map(seg => {
          const wPct = Math.max(1.5, (Number(seg.pct || 0) / scaleMax) * 100);
          const col = colorByKey(seg.colorKey);
          const lbl = wPct >= 14 ? `${esc(seg.task)} ${Math.round(seg.pct)}%` : '';
          return `<div class="stk-seg" style="width:${wPct.toFixed(2)}%;background:${col};" data-det="${esc(seg.detail)}" onmouseenter="setXpuHover(this.dataset.det)" onclick="setXpuHover(this.dataset.det)">${lbl}</div>`;
        }).join('');
        const pctCol = tot >= 95 ? '#f87171' : (tot >= 75 ? '#fb923c' : lm.tint);
        return `<div class="stk-row">
          <span class="stk-wlbl mono">${esc(w)}</span>
          <div class="stk-bar">${segs || '<span class="mono" style="font-size:9.5px;color:#475569;padding:2px 6px;">待機 0%</span>'}</div>
          <span class="stk-pct mono" style="color:${pctCol}">${tot > 0.1 ? tot.toFixed(0) + '%' : '0%'}</span>
        </div>`;
      }).join('');
      const s10 = (stacked['10s'] && stacked['10s'][lm.key]) ? stacked['10s'][lm.key] : { totalMsPer60f: 0 };
      return `<div class="stk-card">
        <div class="stk-hd"><span style="color:${lm.tint}">${lm.title}</span><span class="mono" style="font-size:10.5px;color:var(--mut)">10s均 ${Math.round(s10.totalMsPer60f || 0)}ms/60f</span></div>
        ${rows}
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
  const ov = Number(ct.overlapCount || 0);
  const sk = Number(ct.skippedCount || 0);
  const pill = document.getElementById('xpuAlertPill');
  if (pill) {
    pill.textContent = `幀距 ${lt.gapMs || 0}ms • UI ${lt.lagMs || 0}ms • H264 ${lt.h264Ms || 0}ms • 搶佔 ${ov}次 • 略過 ${sk}次`;
    pill.style.color = (ov > 0 || (lt.gapMs || 0) >= 40) ? '#f87171' : '#4ade80';
  }
  renderStacked60fAndMem(ct);

  const stats = ct.taskStats || [];
  const laneBg = { GPU:'#4ade80', ANE:'#a855f7', CPU:'#22d3ee', MEM:'#fb923c' };
  document.getElementById('xpuTaskBody').innerHTML = stats.length
    ? stats.map(st => `<tr>
        <td><span class="lane-tag" style="background:${laneBg[st.lane] || '#94a3b8'}">${esc(st.lane)}</span></td>
        <td style="color:#f8fafc;font-weight:700;">${esc(st.task)}</td>
        <td style="color:#94a3b8;font-size:10.5px;">${esc(st.detail || '')}</td>
        <td>${st.count}</td>
        <td>${st.avgMs}ms</td>
        <td style="color:${st.maxMs > 250 ? '#fb923c' : '#cbd5e1'}">${st.maxMs}ms</td>
        <td>${Math.round(st.totalMs)}ms</td>
        <td><span style="color:var(--cyan);font-weight:700;">${st.sharePct}%</span></td>
      </tr>`).join('')
    : '<tr><td colspan="8" style="color:var(--mut)">此時間區間內無任務塊（連線 PS5 或啟動 AI 後即時顯示各時段執行的 Workload）</td></tr>';

  drawXpuCanvas(ct);
}

async function fetchXpuData() {
  if (document.hidden || xpuPaused) return;
  try {
    const r = await fetch(`/api/compute_timeline?window=${xpuWindowSec}`, { cache: 'no-store' });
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

function stopAllVideo() {
  if (h264Ac) { try { if (h264Ac.close) h264Ac.close(); else if (h264Ac.abort) h264Ac.abort(); } catch (_) {} h264Ac = null; }
  if (h264Dec) { try { h264Dec.close(); } catch (_) {} h264Dec = null; }
  if (pendingFrame) { try { pendingFrame.close(); } catch (_) {} pendingFrame = null; }
  iVideo.removeAttribute('src');
  iVideo.style.display = 'none';
  cVideo.style.display = 'none';
}

function paintFrame() {
  rafOn = false;
  const f = pendingFrame;
  pendingFrame = null;
  if (!f) return;
  if (cVideo.width !== f.displayWidth || cVideo.height !== f.displayHeight) {
    cVideo.width = f.displayWidth;
    cVideo.height = f.displayHeight;
  }
  if (cVideo.style.display !== 'block') {
    cVideo.style.display = 'block';
    iVideo.style.display = 'none';
  }
  cVideo.getContext('2d', { alpha: false, desynchronized: true }).drawImage(f, 0, 0);
  f.close();
  fCnt++;
  const now = performance.now();
  if (now - fTs >= 1000) {
    vBadge.textContent = `⚡ H.264 ${Math.round(fCnt * 1000 / (now - fTs))} fps`;
    fCnt = 0; fTs = now;
  }
}

async function startH264() {
  if (h264Ac) return;
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/h264`);
  ws.binaryType = 'arraybuffer';
  h264Ac = ws;
  vBadge.textContent = '⚡ 連線 WebSocket H.264...';
  let waitKey = true, tsUs = 0;
  let lastPaintTs = performance.now();
  const stallWatch = setInterval(() => {
    if (h264Ac !== ws) { clearInterval(stallWatch); return; }
    if (!document.hidden && !videoHidden && lite.connected && (performance.now() - lastPaintTs) > 3000) {
      clearInterval(stallWatch);
      vBadge.textContent = '⚡ 重連 H.264 關鍵幀...';
      stopAllVideo();
      setTimeout(syncVideo, 150);
    }
  }, 1500);

  ws.onmessage = (ev) => {
    if (h264Ac !== ws) return;
    if (typeof ev.data === 'string') {
      try {
        const meta = JSON.parse(ev.data);
        const dec = new VideoDecoder({
          output: (f) => {
            lastPaintTs = performance.now();
            if (pendingFrame) { try { pendingFrame.close(); } catch (_) {} }
            pendingFrame = f;
            if (!rafOn) { rafOn = true; requestAnimationFrame(paintFrame); }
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
    // Tolerate brief browser bursts up to 18 frames without freezing video waiting for distant IDR!
    if (h264Dec.decodeQueueSize > 18 && !isKey) return;
    tsUs += 16667;
    h264Dec.decode(new EncodedVideoChunk({ type: isKey ? 'key' : 'delta', timestamp: tsUs, data: arr.subarray(1) }));
  };
  ws.onerror = () => { clearInterval(stallWatch); if (h264Ac === ws) { stopAllVideo(); vBadge.textContent = '重連中...'; setTimeout(syncVideo, 1000); } };
  ws.onclose = () => { clearInterval(stallWatch); if (h264Ac === ws) { h264Ac = null; vBadge.textContent = '重連中...'; setTimeout(syncVideo, 1000); } };
}

function syncVideo() {
  const want = !document.hidden && !videoHidden && lite.connected && lite.webLiveEnabled !== false;
  if (!want) { stopAllVideo(); vBadge.textContent = lite.connected ? '畫面已隱藏' : '等待 PS5 連線'; return; }
  if (streamMode === 'h264') {
    startH264();
  } else if (!iVideo.src) {
    cVideo.style.display = 'none';
    iVideo.style.display = 'block';
    iVideo.src = '/api/stream.mjpg?t=' + Date.now();
    vBadge.textContent = '🖼️ MJPEG';
  }
}

/* High-Precision Live FSD 214x120 HUD + 2D BEV Radar Overlay */
const cFsdHud = document.getElementById('cFsdHud');
let fsdHudUserPref = null;
let videoArOn = false;
let fsdHudTimer = null;
let fsdBusy = false;

function toggleVideoAr() {
  videoArOn = !videoArOn;
  updateFsdButton();
}

function isFsdHudActive() {
  if (fsdHudUserPref !== null) return fsdHudUserPref;
  return !!lite.fsdHudEnabled;
}

function updateFsdButton() {
  const on = isFsdHudActive();
  const b = document.getElementById('bFsd');
  if (b) {
    b.textContent = on ? '🗺️ 環境模擬 ON' : '🗺️ 環境模擬';
    b.className = on ? 'ok' : '';
  }
  const bAr = document.getElementById('bAr');
  if (bAr) {
    bAr.textContent = videoArOn ? '🎨 畫面疊層 ON' : '🎨 畫面疊層';
    bAr.className = videoArOn ? 'on' : '';
  }
  // Keep video clean unless user explicitly turns on 畫面疊層!
  cFsdHud.style.display = (on && videoArOn && !videoHidden && lite.connected) ? 'block' : 'none';
  if (on && !videoHidden && !document.hidden && lite.connected) {
    if (!fsdHudTimer) {
      pollFsdHud();
      fsdHudTimer = setInterval(pollFsdHud, 110);
    }
  } else if (fsdHudTimer) {
    clearInterval(fsdHudTimer);
    fsdHudTimer = null;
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
  const want = webDepthEnabled && !document.hidden && lite.connected && lite.webLiveEnabled !== false;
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
  const maxR = 36;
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
    if (!padUnlocked) return;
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
  const maxR = 34;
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

function renderTreeDOM() {
  if (!lastTreeData) return;
  const all = lastTreeData.nodes || [];
  lastNodesById = {};
  all.forEach(n => { lastNodesById[n.id] = n; });
  const stages = [
    { id:1, idx:'01', name:'感知層', tint:'#22d3ee', flow:'↓ 視訊 / YOLO / Depth / HUD 匯流至大腦' },
    { id:2, idx:'02', name:'思考與意圖層', tint:'#3b82f6', flow:'↓ 輸出 Layer A/B 原子意圖與微目標' },
    { id:3, idx:'03', name:'情境路由與反射層', tint:'#60a5fa', flow:'↓ 鎖定專精狀態機分支（含 QTE/看門狗插隊）' },
    { id:4, idx:'04', name:'專精執行分支層', tint:'#f97316', flow:'↓ 60Hz 控制向量進入安全閘與手把' },
    { id:5, idx:'05', name:'安全閘與手把輸出層', tint:'#2dd4bf', flow:'' }
  ];
  let html = '';
  stages.forEach((st, si) => {
    const sAll = all.filter(n => n.stage === st.id);
    const actCnt = sAll.filter(n => n.active).length;
    const vis = activeOnly ? sAll.filter(n => n.active || n.id === selNodeId) : sAll;
    const list = vis.length ? vis : sAll.slice(0, 1);
    html += `<div class="sband" style="--stint:${st.tint}">
      <div class="shead"><span class="sidx">${st.idx}</span><span class="sname">${st.name}</span><span class="scnt ${actCnt > 0 ? 'on' : ''}">${actCnt}/${sAll.length} 啟用</span></div>
      <div class="sgrid">`;
    list.forEach(n => {
      const sel = selNodeId === n.id;
      const topP = si > 0 ? '<span class="tport in"></span>' : '';
      const botP = si < stages.length - 1 ? '<span class="tport out"></span>' : '';
      html += `<div class="tnode ${n.active ? 'on' : ''} ${sel ? 'sel' : ''}" data-nid="${esc(n.id)}" style="--ntint:${n.tint || st.tint}" onclick="selectNode('${esc(n.id)}')">
        ${topP}${botP}
        <div style="display:flex;align-items:center;justify-content:space-between;gap:4px;">
          <div style="font-weight:800;font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"><span class="tcode">${esc(n.code || '')}</span>${esc(n.title)}</div>
        </div>
        <div class="mono" style="color:${n.active ? '#86efac' : 'var(--mut)'};margin-top:2px;">${esc(n.status)}</div>
        ${n.summary ? `<div class="tsum" style="color:#cbd5e1;margin-top:3px;font-size:11px;">${esc(n.summary)}</div>` : ''}
      </div>`;
    });
    html += `</div></div>`;
    if (si < stages.length - 1) {
      const nextAct = all.some(n => n.stage === stages[si + 1].id && n.active);
      html += `<div class="sconn"><span class="sconn-pill ${(actCnt > 0 && nextAct) ? 'on' : ''}" style="--ctint:${st.tint}">${esc(st.flow)}</span></div>`;
    }
  });
  document.getElementById('treeList').innerHTML = html;

  const insp = document.getElementById('gwInsp');
  const sn = selNodeId ? lastNodesById[selNodeId] : null;
  if (!sn) {
    insp.classList.remove('open');
  } else {
    document.getElementById('gwInspTitle').textContent = `[${sn.code || '-'}] ${sn.title}（${sn.status}）`;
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
  requestAnimationFrame(drawWires);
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
    document.getElementById('pBranch').textContent = lite.branch || '待命';
    const hpStr = (typeof lite.hpBars === 'number' && lite.hpBars >= 0) ? `HP ${lite.hpBars}/${lite.hpMaxBars}格` : `HP ${lite.hp >= 0 ? lite.hp + '%' : '滿血'}`;
    document.getElementById('pHud').textContent = `${hpStr} • ★${lite.wanted}`;
    document.getElementById('pTx').textContent = '輸出：' + (lite.txSummary || '-');
    document.getElementById('bConn').textContent = lite.connected ? '斷線' : '⚡ 連線';
    document.getElementById('bConn').className = lite.connected ? '' : 'ok';
    document.getElementById('bAi').textContent = lite.aiRunning ? '⏹ 停止 AI' : '▶ 啟動 AI';
    document.getElementById('bAi').className = lite.aiRunning ? 'err' : 'ok';
    if (!goalsLoaded && (lite.longTermGoal || lite.shortTermGoal)) {
      document.getElementById('inLT').value = lite.longTermGoal || '';
      document.getElementById('inST').value = lite.shortTermGoal || '';
      goalsLoaded = true;
    }
    renderActionChain(lite.actionChain);
    syncLivePad(lite.pad);
    syncVideo();
    syncWebDepthStream();
    const dfEl = document.getElementById('depthFpsBadge');
    if (dfEl) {
      const df = Number(lite.depthCompositeFPS || 0);
      dfEl.textContent = df > 0 ? `${df.toFixed(0)} FPS` : '-- FPS';
    }
    updateFsdButton();
    if (!isFsdHudActive()) updateSidePerception(lite.vision, lite.intentTarget, null);
  } catch (_) {}
}

async function fetchTabData() {
  if (document.hidden || curTab === 'pad') return;
  try {
    if (curTab === 'tree') {
      const d = await (await fetch('/api/tree', { cache: 'no-store' })).json();
      const h = JSON.stringify(d) + activeOnly;
      if (h === lastTreeHash) return;
      lastTreeHash = h;
      lastTreeData = d;
      document.getElementById('treeRoute').textContent = '路由：' + (d.activeRoute || '-');
      document.getElementById('bActOnly').className = activeOnly ? 'on' : '';
      renderTreeDOM();
    } else if (curTab === 'chain') {
      const d = await (await fetch('/api/chain', { cache: 'no-store' })).json();
      const h = JSON.stringify(d);
      if (h === lastChainHash) return;
      lastChainHash = h;
      lastChainData = d;
      renderActionChain(d.actionChain);
      renderIntentEvents();
    } else if (curTab === 'xpu') {
      await fetchXpuData();
    } else if (curTab === 'tuning') {
      const d = await (await fetch('/api/tuning_lite', { cache: 'no-store' })).json();
      const h = JSON.stringify(d);
      if (h === lastTuneHash) return;
      lastTuneHash = h;
      const best = Object.entries(d.bestTimeByLevel || {}).map(([k, v]) => `${k}:${v}s`).join(' | ');
      document.getElementById('tuneMeta').textContent = `目前關卡：${d.level}（限時 ${d.timeoutSec}s）｜最佳：${best || '-'}`;
      document.getElementById('tuneHist').innerHTML = (d.history || []).map(x =>
        `<div class="hist"><div><b>[${esc(x.level)}] ${esc(x.status)}</b> <span class="mono" style="color:var(--mut)">${esc(x.timestamp)}</span></div><div style="color:#cbd5e1">${esc(x.result)}</div>${x.proof ? `<video controls preload="none" src="/api/proof/${encodeURIComponent(x.proof)}"></video>` : ''}</div>`
      ).join('') || '<div style="color:var(--mut)">尚無紀錄</div>';
    } else if (curTab === 'tl') {
      const d = await (await fetch('/api/timeline_lite', { cache: 'no-store' })).json();
      const h = JSON.stringify(d);
      if (h === lastTlHash) return;
      lastTlHash = h;
      document.getElementById('tlList').innerHTML = (d.items || []).map(i =>
        `<div class="hist"><span style="color:var(--acc)">${esc(i.ts)}</span> <b>${esc(i.src)}</b> ${esc(i.detail)}</div>`
      ).join('') || '尚無時間軸紀錄';
    }
  } catch (_) {}
}

window.addEventListener('resize', () => {
  requestAnimationFrame(drawWires);
  if (curTab === 'xpu' && lastXpuData) requestAnimationFrame(() => drawXpuCanvas(lastXpuData));
});
if (typeof ResizeObserver !== 'undefined') {
  new ResizeObserver(() => requestAnimationFrame(drawWires)).observe(document.getElementById('treeList'));
}
document.addEventListener('visibilitychange', () => { syncVideo(); syncWebDepthStream(); });
document.getElementById('bMode').textContent = streamMode === 'h264' ? '⚡ H.264 60fps' : '🖼️ MJPEG';
pollLite();
fetchTabData();
setInterval(pollLite, 900);
setInterval(fetchTabData, 1200);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
