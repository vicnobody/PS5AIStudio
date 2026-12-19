#!/usr/bin/env python3
"""
PS5 AI Studio — Standalone Lightweight Web Gateway (Port 8767)
Decoupled OS process from PS5GeminiAgent:
- Polls 127.0.0.1:8766/api/status once per second in background, slicing 136KB -> <1KB endpoints.
- GZip compresses HTML & JSON; proxies /api/stream.h264 (native 60 FPS WebCodecs) & /api/stream.mjpg.
- Ultra-light ~14KB responsive UI with zero DOM thrashing and rAF-paced H.264 canvas rendering.
"""
from __future__ import annotations

import asyncio
import json
import os
import struct
import time
from typing import Any, Dict, Optional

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
    tc = d.get("tuningCurriculum") or {}
    return {
        "ok": bool(d),
        "ts": round(_cached_ts, 2),
        "connected": bool(d.get("connected", False)),
        "connecting": bool(d.get("connecting", False)),
        "webLiveEnabled": bool(d.get("webLiveEnabled", True)),
        "aiRunning": bool(d.get("aiRunning", False)),
        "liveControl": bool(d.get("liveControl", False)),
        "videoFPS": d.get("videoFPS", 0),
        "videoRes": d.get("videoRes", "-"),
        "aiFPS": d.get("aiFPS", 0),
        "activeRoute": d.get("activeRoute", "-"),
        "branch": s4.get("activeBranchZh") or d.get("decisionSource") or "待命",
        "decisionSource": d.get("decisionSource", ""),
        "txSummary": d.get("txSummary", ""),
        "errorMessage": d.get("errorMessage", ""),
        "hp": s1.get("healthPct", 100),
        "stamina": s1.get("staminaPct", 100),
        "wanted": s1.get("wantedStars", 0),
        "level": tc.get("level", ""),
        "progressPct": tc.get("progressPct", 0),
        "elapsedSec": tc.get("elapsedSec", 0),
        "timeoutSec": tc.get("timeoutSec", 0),
        "curriculumStatus": tc.get("statusText", ""),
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
    nodes = [
        # Stage 1: Perception
        {
            "stage": 1, "stageTitle": "S1 感知",
            "title": "🎥 PS5 H.264 串流",
            "active": (s1.get("videoFps") or 0) > 0,
            "status": f"{s1.get('videoFps', 0)} FPS • {s1.get('videoRes', '-')}",
            "summary": f"主角偵測={s1.get('charDetected', False)} • 碰撞={s1.get('collision', False)}",
        },
        {
            "stage": 1, "stageTitle": "S1 感知",
            "title": "🎯 YOLO-ANE 偵測",
            "active": bool(s1.get("yoloEnabled")) and (s1.get("yoloCount") or 0) > 0,
            "status": f"{s1.get('yoloCount', 0)} 物件 • {s1.get('yoloHz', 0)} Hz",
            "summary": f"小地圖={s1.get('minimapDest', '無')} • 提示={s1.get('hudPromptBtn', 'none')}",
        },
        {
            "stage": 1, "stageTitle": "S1 感知",
            "title": "🌊 DepthAnything 深度",
            "active": bool(s1.get("depthEnabled")) and (s1.get("depthHz") or 0) > 0,
            "status": f"L/C/R = {s1.get('depthL', '-')}/{s1.get('depthC', '-')}/{s1.get('depthR', '-')}",
            "summary": f"{s1.get('depthHz', 0)} Hz • {s1.get('depthMs', 0)}ms",
        },
        {
            "stage": 1, "stageTitle": "S1 感知",
            "title": "⚡ Swift S0 特徵",
            "active": bool(s1.get("s0Mode")),
            "status": f"模式={s1.get('s0Mode', '-')} ({s1.get('s0Conf', 0)}%)",
            "summary": f"抽取 {s1.get('s0ExtractUs', 0)}µs • {s2.get('s0BodySummary', '')[:70]}",
        },
        {
            "stage": 1, "stageTitle": "S1 感知",
            "title": "🔊 HUD / 聲學",
            "active": bool(s1.get("hudActive") or s1.get("audioActive") or s1.get("minimapHasDest") or (s1.get("wantedStars") or 0) > 0),
            "status": f"HP {s1.get('healthPct', -1)} • ★{s1.get('wantedStars', 0)} • {s1.get('audioSummary', '安靜')}",
            "summary": f"邊緣威脅={s1.get('edgeThreat', 'none')}",
        },
        # Stage 2: Strategy & Thinking
        {
            "stage": 2, "stageTitle": "S2 思考",
            "title": "🧠 本地 VLM 觀察",
            "active": bool(vlm_status) and ("已卸載" not in vlm_status) and ("停用" not in vlm_status),
            "status": f"{vlm_status or '待命'} ({round(s2.get('localVLMMs') or 0)}ms)",
            "summary": (s2.get("localVLMObs") or "")[:90],
        },
        {
            "stage": 2, "stageTitle": "S2 思考",
            "title": "🎯 S2 微目標",
            "active": bool(s2.get("committedMicroGoal") or s2.get("sys2Source")),
            "status": f"{s2.get('sys2Status', '-')} • FSM={s2.get('committedFSM', '-')}",
            "summary": f"{s2.get('committedMicroGoal') or s2.get('sys2Source') or '-'}",
        },
        {
            "stage": 2, "stageTitle": "S2 思考",
            "title": "☁️ 雲端 S3 稽核",
            "active": bool(s2.get("cloudAllowed")) and (s2.get("cloudCalls") or 0) > 0,
            "status": f"呼叫 {s2.get('cloudCalls', 0)} 次",
            "summary": (s2.get("cloudHandling") or s2.get("cloudDiagnosis") or "未觸發")[:90],
        },
        # Stage 3: Routing & Reflex
        {
            "stage": 3, "stageTitle": "S3 路由",
            "title": "🧭 Jev 情境路由",
            "active": True,
            "status": f"{s3.get('situationZh', '-')} • {s3.get('fastMs', 0)}ms",
            "summary": f"路由={s3.get('activeRoute', '-')} • 確認開車={s3.get('confirmedDriving', False)}",
        },
        {
            "stage": 3, "stageTitle": "S3 路由",
            "title": "⚡ P1 QTE 反射",
            "active": bool(s3.get("qteActive")),
            "status": f"類型={s3.get('qteType', 'none')}",
            "summary": s3.get("qteStatus") or "待命",
        },
        {
            "stage": 3, "stageTitle": "S3 路由",
            "title": "🛡️ Watchdog 脫困",
            "active": bool(s3.get("watchdogActive")),
            "status": f"卡住={s3.get('stuckSec', 0)}s",
            "summary": s3.get("watchdogMsg") or "正常",
        },
        # Stage 4: Specialist Branch
        {
            "stage": 4, "stageTitle": "S4 分支",
            "title": "🚗 開車專精",
            "active": br == "driving",
            "status": "啟用中" if br == "driving" else "待命",
            "summary": (s4.get("branchSummary") or "")[:90] if br == "driving" else "",
        },
        {
            "stage": 4, "stageTitle": "S4 分支",
            "title": "🚶 步行與 CV 互動",
            "active": br == "on_foot_cv",
            "status": "啟用中" if br == "on_foot_cv" else "待命",
            "summary": (s4.get("branchSummary") or "")[:90] if br == "on_foot_cv" else "",
        },
        {
            "stage": 4, "stageTitle": "S4 分支",
            "title": "📋 選單 / 過場",
            "active": br in ("menu_ocr", "cutscene_dialogue"),
            "status": s4.get("activeBranchZh", br) if br in ("menu_ocr", "cutscene_dialogue") else "待命",
            "summary": (s4.get("branchSummary") or "")[:90] if br in ("menu_ocr", "cutscene_dialogue") else "",
        },
        {
            "stage": 4, "stageTitle": "S4 分支",
            "title": "🚨 反射中斷 / 接管",
            "active": br == "reflex_interrupt" or bool(s4.get("humanTakeover")),
            "status": "人類接管" if s4.get("humanTakeover") else ("中斷中" if br == "reflex_interrupt" else "待命"),
            "summary": (s4.get("branchSummary") or "")[:90] if (br == "reflex_interrupt" or s4.get("humanTakeover")) else "",
        },
        # Stage 5: Safety Gate & Output
        {
            "stage": 5, "stageTitle": "S5 輸出",
            "title": "🔒 載具安全閘",
            "active": bool(s5.get("r2GateEnabled", True)),
            "status": "已攔截 R2/L2" if s5.get("r2Blocked") else "監控中",
            "summary": (s5.get("r2Reason") or "")[:90],
        },
        {
            "stage": 5, "stageTitle": "S5 輸出",
            "title": "🎮 DualSense 輸出",
            "active": True,
            "status": (s5.get("txSummary") or "-")[:60],
            "summary": (s5.get("decisionSource") or "")[:90],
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
            for item in tl[:25]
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
        await asyncio.sleep(1.0)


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
                # Send single framed AU: [1-byte isKey][raw Annex-B AU] directly over unbuffered WebSocket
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
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>PS5 AI Studio — 極速串流控制台</title>
<style>
:root{--bg:#090d16;--card:#111827;--bd:#1f2937;--txt:#f3f4f6;--mut:#9ca3af;--acc:#38bdf8;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444;}
*{box-sizing:border-box;margin:0;padding:0;-webkit-tap-highlight-color:transparent;}
body{background:var(--bg);color:var(--txt);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;font-size:13px;line-height:1.4;overflow-x:hidden;}
.wrap{max-width:1180px;margin:0 auto;padding:8px 10px 40px;}
.bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px;background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:7px 10px;margin-bottom:8px;}
.pill{padding:3px 8px;border-radius:999px;background:#1e293b;font-size:11.5px;white-space:nowrap;}
.spacer{flex:1;}
button{background:#1e293b;color:var(--txt);border:1px solid #334155;border-radius:8px;padding:5px 10px;font-size:12px;cursor:pointer;touch-action:manipulation;}
button:active{transform:scale(.97);}
button.ok{background:#14532d;border-color:#22c55e;color:#dcfce7;}
button.err{background:#7f1d1d;border-color:#ef4444;color:#fee2e2;}
button.on{background:#0c4a6e;border-color:var(--acc);color:#e0f2fe;}
.vbox{position:relative;width:100%;aspect-ratio:16/9;max-height:58vh;background:#020617;border:1px solid var(--bd);border-radius:10px;overflow:hidden;margin-bottom:8px;display:flex;align-items:center;justify-content:center;}
.vbox canvas,.vbox img{width:100%;height:100%;object-fit:contain;display:none;}
.vbadge{position:absolute;top:8px;left:8px;background:rgba(2,6,23,.72);padding:2px 8px;border-radius:6px;font-size:11px;font-family:ui-monospace,monospace;color:#38bdf8;pointer-events:none;}
.tabs{display:flex;gap:6px;overflow-x:auto;margin-bottom:8px;padding-bottom:2px;}
.tab{flex:1;min-width:78px;text-align:center;padding:7px 8px;font-weight:600;}
.panel{display:none;background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:10px;}
.panel.active{display:block;}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;}
.pad-grid{display:grid;grid-template-columns:repeat(3,54px);gap:6px;justify-content:center;}
.pad-btn{height:44px;font-weight:700;font-size:14px;user-select:none;}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;}
.tree-cols{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px;}
@media(max-width:860px){.tree-cols{grid-template-columns:1fr;}}
.stage-col{background:#0b1220;border:1px solid var(--bd);border-radius:8px;padding:7px;}
.stage-hd{font-size:11.5px;font-weight:700;color:var(--acc);margin-bottom:6px;padding-bottom:4px;border-bottom:1px solid var(--bd);}
.node{border:1px solid var(--bd);border-radius:8px;padding:7px 8px;margin-bottom:6px;background:#0f172a;}
.node:last-child{margin-bottom:0;}
.node.on{border-color:#22c55e;background:#052e16;}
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
    <span class="pill mono" id="pHud">HP 100 • ★0</span>
    <div class="spacer"></div>
    <button id="bMode" class="on" onclick="toggleMode()">⚡ H.264 60fps</button>
    <button id="bVis" onclick="toggleVideo()">👁 隱藏畫面</button>
    <button id="bConn" class="ok" onclick="act(lite.connected?'disconnect':'connect')">⚡ 連線</button>
    <button id="bAi" onclick="act(lite.aiRunning?'stop_ai':'start_ai')">▶ AI</button>
  </div>

  <div class="vbox" id="vbox">
    <span class="vbadge" id="vBadge">連線串流中...</span>
    <canvas id="cVideo"></canvas>
    <img id="iVideo" alt="PS5">
  </div>

  <div class="tabs">
    <button class="tab on" data-t="pad" onclick="setTab('pad')">🎮 遠端手把</button>
    <button class="tab" data-t="tree" onclick="setTab('tree')">🌳 決策樹</button>
    <button class="tab" data-t="tuning" onclick="setTab('tuning')">🧪 AI調適</button>
    <button class="tab" data-t="tl" onclick="setTab('tl')">📜 時間軸</button>
  </div>

  <div class="panel active" id="p-pad">
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:10px;flex-wrap:wrap;">
      <button id="bLock" onclick="togglePadLock()">🔒 手把已鎖定（點此解鎖）</button>
      <span class="mono" id="pTx" style="color:var(--mut)">輸出：-</span>
    </div>
    <div class="grid2" id="padArea" style="opacity:.45;pointer-events:none;">
      <div>
        <div style="text-align:center;color:var(--mut);margin-bottom:6px;">左搖桿移動</div>
        <div class="pad-grid">
          <div></div><button class="pad-btn" data-stick="l" data-x="0" data-y="-1">↑</button><div></div>
          <button class="pad-btn" data-stick="l" data-x="-1" data-y="0">←</button>
          <button class="pad-btn" data-stick="l" data-x="0" data-y="0">●</button>
          <button class="pad-btn" data-stick="l" data-x="1" data-y="0">→</button>
          <div></div><button class="pad-btn" data-stick="l" data-x="0" data-y="1">↓</button><div></div>
        </div>
      </div>
      <div>
        <div style="text-align:center;color:var(--mut);margin-bottom:6px;">右搖桿視角</div>
        <div class="pad-grid">
          <div></div><button class="pad-btn" data-stick="r" data-x="0" data-y="-0.8">↑</button><div></div>
          <button class="pad-btn" data-stick="r" data-x="-0.8" data-y="0">←</button>
          <button class="pad-btn" data-stick="r" data-x="0" data-y="0">●</button>
          <button class="pad-btn" data-stick="r" data-x="0.8" data-y="0">→</button>
          <div></div><button class="pad-btn" data-stick="r" data-x="0" data-y="0.8">↓</button><div></div>
        </div>
      </div>
    </div>
  </div>

  <div class="panel" id="p-tree">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <span class="mono" id="treeRoute">路由：-</span>
      <button id="bActOnly" class="on" onclick="activeOnly=!activeOnly;lastTreeHash='';fetchTabData()">✨ 只看啟用節點</button>
    </div>
    <div id="treeList">載入中...</div>
  </div>

  <div class="panel" id="p-tuning">
    <div class="mono" id="tuneMeta" style="margin-bottom:8px;color:var(--acc)">載入中...</div>
    <div id="tuneHist"></div>
  </div>

  <div class="panel" id="p-tl">
    <div id="tlList" class="mono">載入中...</div>
  </div>
</div>

<script>
let lite = {};
let curTab = 'pad';
let streamMode = (typeof VideoDecoder === 'function' && typeof EncodedVideoChunk === 'function') ? 'h264' : 'mjpg';
let videoHidden = false;
let padUnlocked = false;
let activeOnly = true;
let lastTreeHash = '', lastTuneHash = '', lastTlHash = '';

const cVideo = document.getElementById('cVideo');
const iVideo = document.getElementById('iVideo');
const vBadge = document.getElementById('vBadge');

let h264Ac = null, h264Dec = null, pendingFrame = null, rafOn = false;
let fCnt = 0, fTs = performance.now();

function setTab(t) {
  curTab = t;
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('on', b.dataset.t === t));
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('active', p.id === 'p-' + t));
  fetchTabData();
}

function togglePadLock() {
  padUnlocked = !padUnlocked;
  document.getElementById('bLock').textContent = padUnlocked ? '🔓 手把已解鎖（按住操作）' : '🔒 手把已鎖定（點此解鎖）';
  document.getElementById('bLock').className = padUnlocked ? 'ok' : '';
  const area = document.getElementById('padArea');
  area.style.opacity = padUnlocked ? '1' : '.45';
  area.style.pointerEvents = padUnlocked ? 'auto' : 'none';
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

  ws.onmessage = (ev) => {
    if (h264Ac !== ws) return;
    if (typeof ev.data === 'string') {
      try {
        const meta = JSON.parse(ev.data);
        const dec = new VideoDecoder({
          output: (f) => {
            if (pendingFrame) { try { pendingFrame.close(); } catch (_) {} }
            pendingFrame = f;
            if (!rafOn) { rafOn = true; requestAnimationFrame(paintFrame); }
          },
          error: () => { streamMode = 'mjpg'; stopAllVideo(); syncVideo(); }
        });
        dec.configure({ codec: meta.codec || 'avc1.4d4020', optimizeForLatency: true, hardwareAcceleration: 'prefer-hardware' });
        h264Dec = dec;
      } catch (_) { streamMode = 'mjpg'; stopAllVideo(); syncVideo(); }
      return;
    }
    if (!h264Dec || h264Dec.state !== 'configured') return;
    const arr = new Uint8Array(ev.data);
    if (arr.length < 2) return;
    const isKey = arr[0] === 1;
    if (waitKey) { if (!isKey) return; waitKey = false; }
    if (h264Dec.decodeQueueSize > 5 && !isKey) { waitKey = true; return; }
    tsUs += 16667;
    h264Dec.decode(new EncodedVideoChunk({
      type: isKey ? 'key' : 'delta',
      timestamp: tsUs,
      data: arr.subarray(1)
    }));
  };
  ws.onerror = () => {
    if (h264Ac === ws) { stopAllVideo(); vBadge.textContent = '重連中...'; setTimeout(syncVideo, 1500); }
  };
  ws.onclose = () => {
    if (h264Ac === ws) { h264Ac = null; vBadge.textContent = '重連中...'; setTimeout(syncVideo, 1500); }
  };
}

function syncVideo() {
  const want = !document.hidden && !videoHidden && lite.connected && lite.webLiveEnabled !== false;
  if (!want) { stopAllVideo(); vBadge.textContent = lite.connected ? '畫面已隱藏' : '等待 PS5 連線'; return; }
  if (streamMode === 'h264') {
    startH264();
  } else {
    if (!iVideo.src) {
      cVideo.style.display = 'none';
      iVideo.style.display = 'block';
      iVideo.src = '/api/stream.mjpg?t=' + Date.now();
      vBadge.textContent = '🖼️ MJPEG';
    }
  }
}

async function act(action, extra = {}) {
  await fetch('/api/action', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action, ...extra }) });
}

document.querySelectorAll('[data-stick]').forEach(btn => {
  const stick = btn.dataset.stick, x = parseFloat(btn.dataset.x), y = parseFloat(btn.dataset.y);
  const down = (e) => { e.preventDefault(); act('set_stick', { stick, x, y, active: true }); };
  const up = (e) => { e.preventDefault(); act('set_stick', { stick, x: 0, y: 0, active: false }); };
  btn.addEventListener('pointerdown', down);
  btn.addEventListener('pointerup', up);
  btn.addEventListener('pointerleave', up);
  btn.addEventListener('pointercancel', up);
});

const esc = s => String(s || '').replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

async function pollLite() {
  if (document.hidden) return;
  try {
    const r = await fetch('/api/lite', { cache: 'no-store' });
    lite = await r.json();
    document.getElementById('pConn').textContent = lite.connected ? '🟢 已連線' : (lite.connecting ? '🟡 連線中' : '⚪ 未連線');
    document.getElementById('pFps').textContent = `${lite.videoFPS} FPS • AI ${lite.aiFPS}`;
    document.getElementById('pBranch').textContent = lite.branch || '待命';
    document.getElementById('pHud').textContent = `HP ${lite.hp} • ★${lite.wanted}`;
    document.getElementById('pTx').textContent = '輸出：' + (lite.txSummary || '-');
    document.getElementById('bConn').textContent = lite.connected ? '斷線' : '⚡ 連線';
    document.getElementById('bConn').className = lite.connected ? '' : 'ok';
    document.getElementById('bAi').textContent = lite.aiRunning ? '⏹ 停止 AI' : '▶ 啟動 AI';
    document.getElementById('bAi').className = lite.aiRunning ? 'err' : 'ok';
    syncVideo();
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
      document.getElementById('treeRoute').textContent = '路由：' + (d.activeRoute || '-');
      document.getElementById('bActOnly').className = activeOnly ? 'on' : '';
      const nodes = (d.nodes || []).filter(n => !activeOnly || n.active);
      const stages = [1, 2, 3, 4, 5];
      const names = {1:'1. 感知層', 2:'2. 思考層', 3:'3. 路由層', 4:'4. 分支層', 5:'5. 輸出層'};
      document.getElementById('treeList').innerHTML = `<div class="tree-cols">${stages.map(st => {
        const list = nodes.filter(n => n.stage === st);
        const body = list.map(n =>
          `<div class="node ${n.active ? 'on' : ''}"><div><b>${esc(n.title)}</b></div><div class="mono" style="color:${n.active ? '#86efac' : 'var(--mut)'};margin-top:2px;">${esc(n.status)}</div>${n.summary ? `<div style="color:#cbd5e1;margin-top:3px;font-size:11.5px;">${esc(n.summary)}</div>` : ''}</div>`
        ).join('') || '<div style="color:var(--mut);font-size:11.5px;">待命</div>';
        return `<div class="stage-col"><div class="stage-hd">${names[st]}</div>${body}</div>`;
      }).join('')}</div>`;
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

document.addEventListener('visibilitychange', syncVideo);
document.getElementById('bMode').textContent = streamMode === 'h264' ? '⚡ H.264 60fps' : '🖼️ MJPEG';
pollLite();
setInterval(pollLite, 1000);
setInterval(fetchTabData, 1500);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML, headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
