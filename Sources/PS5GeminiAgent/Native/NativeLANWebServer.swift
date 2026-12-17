import CoreGraphics
import Darwin
import Foundation
import Network

/// Lightweight zero-dependency LAN HTTP server embedded inside the native macOS PS5 Gemini Studio app.
/// Lets any phone, iPad, or computer on the same Wi-Fi/LAN view the live 16:9 PS5 stream,
/// DepthAnythingV2 3D heatmap, YOLO objects, Jev/Meta telemetry, and control AI/goals/buttons!
public final class NativeLANWebServer: @unchecked Sendable {
    public let port: UInt16
    private weak var model: NativePS5StudioModel?
    private var listener: NWListener?
    private let queue = DispatchQueue(label: "ps5.lan.webserver", qos: .userInitiated)

    public init(port: UInt16 = 8765, model: NativePS5StudioModel) {
        self.port = port
        self.model = model
    }

    public static func detectLANIPv4() -> String {
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let firstAddr = ifaddr else { return "127.0.0.1" }
        defer { freeifaddrs(ifaddr) }

        var fallbackIP: String?
        var ptr: UnsafeMutablePointer<ifaddrs>? = firstAddr
        while let current = ptr {
            let flags = Int32(current.pointee.ifa_flags)
            let isUp = (flags & IFF_UP) != 0
            let isLoopback = (flags & IFF_LOOPBACK) != 0
            if isUp && !isLoopback, let addr = current.pointee.ifa_addr, addr.pointee.sa_family == UInt8(AF_INET) {
                var hostBuf = [CChar](repeating: 0, count: Int(NI_MAXHOST))
                if getnameinfo(addr, socklen_t(addr.pointee.sa_len), &hostBuf, socklen_t(hostBuf.count), nil, 0, NI_NUMERICHOST) == 0 {
                    let ip = hostBuf.withUnsafeBufferPointer { buf in
                        String(cString: buf.baseAddress!)
                    }
                    let name = String(cString: current.pointee.ifa_name)
                    if name == "en0" { return ip }
                    if fallbackIP == nil { fallbackIP = ip }
                }
            }
            ptr = current.pointee.ifa_next
        }
        return fallbackIP ?? "127.0.0.1"
    }

    public var lanURLString: String {
        "http://\(Self.detectLANIPv4()):\(port)"
    }

    public func start() {
        guard listener == nil, let nwPort = NWEndpoint.Port(rawValue: port) else { return }
        do {
            let params = NWParameters.tcp
            params.allowLocalEndpointReuse = true
            let l = try NWListener(using: params, on: nwPort)
            l.newConnectionHandler = { [weak self] conn in
                self?.handleConnection(conn)
            }
            l.start(queue: queue)
            self.listener = l
        } catch {
            // Silently ignore if port is already bound by another instance
        }
    }

    public func stop() {
        listener?.cancel()
        listener = nil
    }

    private func handleConnection(_ connection: NWConnection) {
        connection.start(queue: queue)
        receiveHTTPRequest(on: connection, accumulated: Data())
    }

    private func receiveHTTPRequest(on connection: NWConnection, accumulated: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, isComplete, error in
            guard let self else {
                connection.cancel()
                return
            }
            var buffer = accumulated
            if let data, !data.isEmpty {
                buffer.append(data)
            }
            if error != nil {
                connection.cancel()
                return
            }
            if let headerRange = buffer.range(of: Data("\r\n\r\n".utf8)) {
                let headerData = buffer[..<headerRange.lowerBound]
                let bodyStart = headerRange.upperBound
                let headerText = String(data: headerData, encoding: .utf8) ?? ""
                let contentLength = Self.parseContentLength(headerText)
                let currentBodyCount = buffer.count - bodyStart
                if currentBodyCount >= contentLength || isComplete {
                    let bodyData = Data(buffer[bodyStart..<min(buffer.count, bodyStart + max(0, contentLength))])
                    self.route(headerText: headerText, body: bodyData, connection: connection)
                    return
                }
            }
            if isComplete || buffer.count > 512 * 1024 {
                connection.cancel()
                return
            }
            self.receiveHTTPRequest(on: connection, accumulated: buffer)
        }
    }

    private static func parseContentLength(_ headerText: String) -> Int {
        for line in headerText.split(separator: "\r\n") {
            let lower = line.lowercased()
            if lower.hasPrefix("content-length:") {
                let val = line.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)
                return Int(val) ?? 0
            }
        }
        return 0
    }

    private func route(headerText: String, body: Data, connection: NWConnection) {
        let firstLine = headerText.split(separator: "\r\n").first.map(String.init) ?? ""
        let parts = firstLine.split(separator: " ")
        guard parts.count >= 2 else {
            sendResponse(connection, status: "400 Bad Request", contentType: "text/plain", body: Data("Bad Request".utf8))
            return
        }
        let method = String(parts[0]).uppercased()
        let rawPath = String(parts[1])
        let path = rawPath.split(separator: "?").first.map(String.init) ?? rawPath

        if method == "OPTIONS" {
            sendResponse(connection, status: "204 No Content", contentType: "text/plain", body: Data())
            return
        }

        if method == "GET" && (path == "/" || path == "/index.html") {
            let html = Self.dashboardHTML(lanURL: lanURLString)
            sendResponse(connection, status: "200 OK", contentType: "text/html; charset=utf-8", body: Data(html.utf8))
            return
        }

        if method == "GET" && path == "/debug" {
            let html = Self.debugVerificationHTML(lanURL: lanURLString)
            sendResponse(connection, status: "200 OK", contentType: "text/html; charset=utf-8", body: Data(html.utf8))
            return
        }

        if method == "GET" && path == "/api/logs" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{}".utf8))
                    return
                }
                let logsPayload: [String: Any] = [
                    "timestamp": Date().timeIntervalSince1970,
                    "activeRoute": model.activeRoute,
                    "cloudEscalationCount": model.cloudEscalationCount,
                    "errorMessage": model.errorMessage ?? "",
                    "localJevHealth": model.localJevHealthStatus,
                    "videoFPS": model.streamFPS,
                    "aiFPS": round(model.aiActionFPS * 10) / 10,
                    "slowLoopLatencyMs": model.slowLoopLatencyMs,
                    "redGlowRatio": round(model.lastDirectCV.redGlowRatio * 10000) / 10000,
                    "squarePinkRatio": round(model.lastDirectCV.squarePinkRatio * 10000) / 10000,
                    "localJevHistory": model.localJevDebugHistory.prefix(10).map { s in
                        ["step": s.step, "ts": s.timestamp, "ms": s.latencyMs, "q": s.questionCount, "prompt": String(s.inputPromptText.prefix(240)), "out": String(s.rawResponseJSON.prefix(320))] as [String: Any]
                    },
                    "cloudHistory": model.cloudDebugHistory.prefix(10).map { s in
                        ["step": s.step, "ts": s.timestamp, "ms": s.latencyMs, "model": s.model, "out": String(s.rawResponseJSON.prefix(320))] as [String: Any]
                    },
                    "timeline": model.unifiedTimeline.prefix(30).map { ev in
                        ["ts": ev.timestamp, "src": ev.source, "detail": ev.detail, "ms": ev.latencyMs] as [String: Any]
                    }
                ]
                let data = (try? JSONSerialization.data(withJSONObject: logsPayload, options: [])) ?? Data("{}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "GET" && path == "/api/frame.jpg" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model,
                      let cg = model.decoder.latestCGImage(),
                      let jpeg = try? FrameCapturer.encodeJPEG(image: cg, maxDimension: 640, quality: 0.58) else {
                    self?.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: jpeg)
            }
            return
        }

        if method == "GET" && path == "/api/depth.jpg" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model,
                      let hm = model.anePerceptor.latestDepthHeatmap(),
                      let jpeg = try? FrameCapturer.encodeJPEG(image: hm, maxDimension: 384, quality: 0.72) else {
                    self?.sendResponse(connection, status: "204 No Content", contentType: "image/jpeg", body: Data())
                    return
                }
                self.sendResponse(connection, status: "200 OK", contentType: "image/jpeg", body: jpeg)
            }
            return
        }

        if method == "GET" && path == "/api/status" {
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{}".utf8))
                    return
                }
                let payload: [String: Any] = [
                    "lanURL": self.lanURLString,
                    "activeRoute": model.activeRoute,
                    "cloudEscalationCount": model.cloudEscalationCount,
                    "errorMessage": model.errorMessage ?? "",
                    "connected": model.isConnected,
                    "connecting": model.isConnecting,
                    "aiRunning": model.isAIRunning,
                    "liveControl": model.isLiveControl,
                    "metaEnabled": model.isMetaAgentEnabled,
                    "qteActive": model.isQTEActive,
                    "qteType": model.activeQTEType,
                    "qteStatus": model.qteStatusText,
                    "decisionSource": model.currentDecisionSource,
                    "drivingExplanation": model.drivingControlExplanation,
                    "txSummary": model.lastTxSummary,
                    "videoFPS": model.streamFPS,
                    "videoRes": model.videoResolution,
                    "aiFPS": round(model.aiActionFPS * 10) / 10,
                    "slowFPS": round(model.slowLoopFPS * 10) / 10,
                    "slowLatencyMs": model.slowLoopLatencyMs,
                    "localJevHealth": model.localJevHealthStatus,
                    "longTermGoal": model.longTermGoal,
                    "shortTermGoal": model.shortTermGoal,
                    "microGoal": model.microGoal,
                    "microThought": model.microThought,
                    "metaDiagnosis": model.lastMetaDiagnosis,
                    "metaHandling": model.lastMetaHandling,
                    "cvMode": model.lastANE.cvMode,
                    "depth": [
                        "available": model.lastANE.depthAvailable,
                        "left": Int((model.lastANE.depthLeftOpen * 100).rounded()),
                        "center": Int((model.lastANE.depthCenterOpen * 100).rounded()),
                        "right": Int((model.lastANE.depthRightOpen * 100).rounded()),
                        "collision": model.lastANE.frontCollisionRisk,
                        "ms": model.lastANE.depthLatencyMs
                    ],
                    "objects": model.lastANE.detectedObjects.prefix(8).map { o in
                        [
                            "label": o.label,
                            "conf": Int((o.confidence * 100).rounded()),
                            "zone": o.zone,
                            "dist": o.distanceTag,
                            "depthPct": o.depthOpenPct
                        ] as [String: Any]
                    },
                    "jev": model.lastJev.map { j in
                        [
                            "scene": j.sceneState,
                            "situation": j.situationLabel,
                            "intent": j.intentLabel,
                            "benefit": j.expectedBenefitLabel,
                            "throttle": j.throttleChoice,
                            "steer": j.steerChoice,
                            "button": j.buttonChoice
                        ] as [String: Any]
                    } ?? [:],
                    "timeline": model.unifiedTimeline.prefix(12).map { ev in
                        [
                            "ts": ev.timestamp,
                            "src": ev.source,
                            "detail": ev.detail,
                            "ms": ev.latencyMs
                        ] as [String: Any]
                    }
                ]
                let data = (try? JSONSerialization.data(withJSONObject: payload, options: [])) ?? Data("{}".utf8)
                self.sendResponse(connection, status: "200 OK", contentType: "application/json; charset=utf-8", body: data)
            }
            return
        }

        if method == "POST" && path == "/api/action" {
            let json = (try? JSONSerialization.jsonObject(with: body) as? [String: Any]) ?? [:]
            let action = (json["action"] as? String) ?? ""
            Task { @MainActor [weak self] in
                guard let self, let model = self.model else {
                    self?.sendResponse(connection, status: "503 Service Unavailable", contentType: "application/json", body: Data("{\"ok\":false}".utf8))
                    return
                }
                switch action {
                case "connect":
                    model.connect()
                case "disconnect":
                    model.disconnect()
                case "start_ai":
                    model.startAI()
                case "stop_ai":
                    model.stopAI()
                case "toggle_live":
                    model.isLiveControl.toggle()
                case "toggle_meta":
                    model.isMetaAgentEnabled.toggle()
                case "restart_jev":
                    model.restartLocalJevManually()
                case "escalate_cloud":
                    let reason = (json["reason"] as? String) ?? "遠端 Debug 手動請教雲端"
                    Task { await model.escalateSingleShotToCloud(reason: reason) }
                case "clear_error":
                    model.errorMessage = nil
                case "set_stick":
                    let stick = (json["stick"] as? String) ?? "r"
                    let x = (json["x"] as? Double) ?? 0
                    let y = (json["y"] as? Double) ?? 0
                    let active = (json["active"] as? Bool) ?? false
                    if stick == "l" {
                        model.setManualLeftStick(x: x, y: y, active: active)
                    } else {
                        model.setManualRightStick(x: x, y: y, active: active)
                    }
                case "press":
                    if let key = json["key"] as? String, !key.isEmpty {
                        model.pressManual(key)
                    }
                case "set_goals":
                    if let lt = json["longTermGoal"] as? String, !lt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        model.longTermGoal = lt.trimmingCharacters(in: .whitespacesAndNewlines)
                    }
                    if let st = json["shortTermGoal"] as? String, !st.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        model.shortTermGoal = st.trimmingCharacters(in: .whitespacesAndNewlines)
                    }
                default:
                    break
                }
                self.sendResponse(connection, status: "200 OK", contentType: "application/json", body: Data("{\"ok\":true}".utf8))
            }
            return
        }

        sendResponse(connection, status: "404 Not Found", contentType: "text/plain", body: Data("Not Found".utf8))
    }

    private func sendResponse(_ connection: NWConnection, status: String, contentType: String, body: Data) {
        let header = """
        HTTP/1.1 \(status)\r
        Content-Type: \(contentType)\r
        Content-Length: \(body.count)\r
        Cache-Control: no-store, no-cache, must-revalidate\r
        Access-Control-Allow-Origin: *\r
        Access-Control-Allow-Methods: GET, POST, OPTIONS\r
        Access-Control-Allow-Headers: Content-Type\r
        Connection: close\r
        \r\n
        """
        var responseData = Data(header.utf8)
        responseData.append(body)
        connection.send(content: responseData, completion: .contentProcessed { _ in
            connection.cancel()
        })
    }

    private static func dashboardHTML(lanURL: String) -> String {
        """
        <!DOCTYPE html>
        <html lang="zh-Hant">
        <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
        <title>PS5 Gemini Studio — 區網遠端控制台</title>
        <style>
          :root { --bg:#0b0f17; --card:#131a27; --border:#25324a; --cyan:#22d3ee; --green:#22c55e; --red:#ef4444; --orange:#f97316; --purple:#a855f7; }
          * { box-sizing:border-box; }
          body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text",sans-serif; background:var(--bg); color:#f1f5f9; padding:12px; }
          .top { display:flex; flex-wrap:wrap; align-items:center; gap:8px; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:10px 12px; margin-bottom:10px; }
          .title { font-weight:800; font-size:15px; color:var(--cyan); margin-right:auto; }
          .pill { font-size:12px; padding:4px 8px; border-radius:8px; background:#1e293b; font-family:ui-monospace,monospace; }
          button { border:0; border-radius:8px; padding:7px 12px; font-weight:700; font-size:12.5px; cursor:pointer; color:#fff; background:#2563eb; }
          button.red { background:var(--red); }
          button.green { background:#16a34a; }
          button.gray { background:#334155; }
          button.purple { background:#7c3aed; }
          button:active { transform:scale(0.96); }
          .grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(320px, 1fr)); gap:10px; }
          .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:10px; }
          .card h3 { margin:0 0 8px 0; font-size:13px; color:var(--cyan); display:flex; justify-content:space-between; }
          .video-box { width:100%; aspect-ratio:16/9; background:#000; border-radius:8px; overflow:hidden; display:flex; align-items:center; justify-content:center; }
          .video-box img { width:100%; height:100%; object-fit:contain; }
          .qte { background:#dc2626; color:#fff; padding:8px 12px; border-radius:10px; font-weight:800; font-size:13px; margin-bottom:10px; display:none; }
          .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
          input { background:#0f172a; color:#fff; border:1px solid var(--border); border-radius:8px; padding:7px 10px; font-size:13px; flex:1; min-width:140px; }
          .pad { display:grid; grid-template-columns:repeat(4,1fr); gap:6px; margin-top:6px; }
          .pad button { padding:10px 6px; font-size:13px; background:#1e293b; border:1px solid #334155; }
          .mono { font-family:ui-monospace,monospace; font-size:12px; line-height:1.45; }
          .obj-tag { display:inline-block; padding:3px 7px; border-radius:6px; margin:2px; font-size:11.5px; font-weight:700; background:#1e293b; border:1px solid var(--orange); }
          .timeline { max-height:190px; overflow:auto; font-size:11.5px; font-family:ui-monospace,monospace; }
          .tl-row { padding:3px 0; border-bottom:1px solid #1e293b; display:flex; gap:8px; }
        </style>
        </head>
        <body>
        <div id="qteBanner" class="qte"></div>
        <div class="top">
          <div class="title">🎮 PS5 Gemini Studio（區網控制）</div>
          <span class="pill" id="statConn">連線中...</span>
          <span class="pill" id="statFps">0 FPS</span>
          <span class="pill" id="statJev">Jev: -</span>
          <button class="green" id="btnConn" onclick="toggleConn()">⚡ 連線 PS5</button>
          <button id="btnAI" onclick="toggleAI()">▶ 開始 AI</button>
          <button class="gray" id="btnLive" onclick="act('toggle_live')">Live</button>
          <button class="purple" id="btnMeta" onclick="act('toggle_meta')">🧠 Meta</button>
          <button class="gray" onclick="act('restart_jev')">🔄 重啟 Jev</button>
        </div>

        <div class="grid">
          <div class="card">
            <h3><span>📺 PS5 即時畫面 (16:9)</span><span id="resText" class="mono">-</span></h3>
            <div class="video-box"><img id="ps5Img" alt="PS5 Stream"></div>
          </div>
          <div class="card">
            <h3><span>🛣️ DepthAnythingV2 3D 熱力圖</span><span id="depthText" class="mono">-</span></h3>
            <div class="video-box"><img id="depthImg" alt="3D Depth"></div>
          </div>
        </div>

        <div class="grid" style="margin-top:10px;">
          <div class="card">
            <h3><span>🎯 目標設定 & 決策狀態</span><span id="cvModeText" class="mono">-</span></h3>
            <div class="row" style="margin-bottom:6px;">
              <input id="ltInput" placeholder="長期目標">
              <input id="stInput" placeholder="短期目標">
              <button onclick="saveGoals()">套用</button>
            </div>
            <div class="mono" style="color:#4ade80; margin-bottom:4px;" id="decSrc">決策來源：-</div>
            <div class="mono" style="color:#facc15; margin-bottom:4px;" id="drvExp">-</div>
            <div class="mono" style="color:#94a3b8;" id="txText">-</div>
            <div class="mono" style="margin-top:6px;" id="jevBox">-</div>
          </div>

          <div class="card">
            <h3><span>🕹️ 遠端手把按鍵 & YOLO 物件</span><span class="mono">\(lanURL)</span></h3>
            <div class="pad">
              <button onclick="press('l2')">L2</button>
              <button onclick="press('l1')">L1</button>
              <button onclick="press('r1')">R1</button>
              <button onclick="press('r2')">R2</button>
              <button onclick="press('move_forward')">↑</button>
              <button onclick="press('triangle')" style="color:#4ade80">△</button>
              <button onclick="press('square')" style="color:#f472b6">□</button>
              <button onclick="press('circle')" style="color:#f87171">○</button>
              <button onclick="press('move_left')">←</button>
              <button onclick="press('move_back')">↓</button>
              <button onclick="press('move_right')">→</button>
              <button onclick="press('cross')" style="color:#60a5fa">✕</button>
              <button onclick="press('l3')">L3</button>
              <button onclick="press('r3')">R3</button>
              <button onclick="press('options')">OPT</button>
              <button onclick="press('touchpad')">PAD</button>
            </div>
            <div style="margin-top:8px;" id="objBox"></div>
          </div>
        </div>

        <div class="card" style="margin-top:10px;">
          <h3><span>📜 全系統即時時間軸</span></h3>
          <div class="timeline" id="tlBox"></div>
        </div>

        <script>
        let state = {};
        let goalsInit = false;
        async function act(action, extra={}) {
          await fetch('/api/action', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action, ...extra}) });
          pollStatus();
        }
        function press(key) { act('press', {key}); }
        function toggleConn() { act(state.connected ? 'disconnect' : 'connect'); }
        function toggleAI() { act(state.aiRunning ? 'stop_ai' : 'start_ai'); }
        function saveGoals() {
          act('set_goals', { longTermGoal: document.getElementById('ltInput').value, shortTermGoal: document.getElementById('stInput').value });
        }

        function refreshImages() {
          const t = Date.now();
          const f = new Image();
          f.onload = () => { document.getElementById('ps5Img').src = f.src; };
          f.src = '/api/frame.jpg?t=' + t;
          const d = new Image();
          d.onload = () => { document.getElementById('depthImg').src = d.src; };
          d.src = '/api/depth.jpg?t=' + t;
        }
        setInterval(refreshImages, 140);

        async function pollStatus() {
          try {
            const r = await fetch('/api/status');
            state = await r.json();
            document.getElementById('statConn').textContent = state.connected ? '🟢 已連線' : (state.connecting ? '🟡 連線中' : '⚪ 未連線');
            document.getElementById('statFps').textContent = `${state.videoFPS} FPS • AI ${state.aiFPS} FPS`;
            document.getElementById('statJev').textContent = `Jev: ${state.localJevHealth}`;
            document.getElementById('resText').textContent = state.videoRes || '-';
            const btnConn = document.getElementById('btnConn');
            btnConn.textContent = state.connected ? '斷線' : '⚡ 連線 PS5';
            btnConn.className = state.connected ? 'gray' : 'green';
            const btnAI = document.getElementById('btnAI');
            btnAI.textContent = state.aiRunning ? '■ 停止 AI' : '▶ 開始 AI';
            btnAI.className = state.aiRunning ? 'red' : '';
            document.getElementById('btnLive').textContent = state.liveControl ? '🟢 LIVE 操控中' : '⚪ DRY-RUN';
            document.getElementById('btnMeta').textContent = state.metaEnabled ? '🧠 Meta 開' : '🧠 Meta 關';
            const qte = document.getElementById('qteBanner');
            if (state.qteActive) { qte.style.display='block'; qte.textContent = state.qteStatus; } else { qte.style.display='none'; }
            if (!goalsInit) {
              document.getElementById('ltInput').value = state.longTermGoal || '';
              document.getElementById('stInput').value = state.shortTermGoal || '';
              goalsInit = true;
            }
            document.getElementById('cvModeText').textContent = `CV: ${state.cvMode}`;
            document.getElementById('decSrc').textContent = `🎮 ${state.decisionSource}`;
            document.getElementById('drvExp').textContent = state.drivingExplanation;
            document.getElementById('txText').textContent = state.txSummary;
            const d = state.depth || {};
            document.getElementById('depthText').textContent = d.available ? `L:${d.left}% C:${d.center}% R:${d.right}% (${d.ms}ms)` : '待命';
            const j = state.jev || {};
            document.getElementById('jevBox').textContent = j.situation ? `⚡ Jev: [${j.scene}] ${j.situation} → ${j.intent} (${j.throttle}/${j.steer}/${j.button})` : '⚡ Jev: 待命';
            const objs = state.objects || [];
            document.getElementById('objBox').innerHTML = objs.length
              ? objs.map(o => `<span class="obj-tag">${o.label} ${o.conf}% ${o.zone} ${o.dist}(${o.depthPct}%)</span>`).join('')
              : '<span class="mono" style="color:#64748b">無偵測物件</span>';
            const tl = state.timeline || [];
            document.getElementById('tlBox').innerHTML = tl.map(e =>
              `<div class="tl-row"><span style="color:#64748b">${e.ts}</span><span style="color:#22d3ee;min-width:92px">${e.src}</span><span>${e.detail}</span></div>`
            ).join('');
          } catch(e) {}
        }
        setInterval(pollStatus, 450);
        pollStatus();
        refreshImages();
        </script>
        </body>
        </html>
        """
    }

    private static func debugVerificationHTML(lanURL: String) -> String {
        """
        <!DOCTYPE html>
        <html lang="zh-Hant">
        <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>PS5 Agent — 除錯與自我驗證介面</title>
        <style>
          body { margin:0; font-family:ui-monospace,-apple-system,monospace; background:#090d14; color:#e2e8f0; padding:14px; }
          .bar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; background:#111827; border:1px solid #1f2937; padding:10px; border-radius:10px; margin-bottom:10px; }
          button { border:0; border-radius:6px; padding:6px 11px; font-weight:700; cursor:pointer; color:#fff; background:#2563eb; }
          button.purple { background:#7c3aed; } button.gray { background:#334155; } button.green { background:#16a34a; }
          .grid { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
          .box { background:#111827; border:1px solid #1f2937; border-radius:10px; padding:10px; }
          pre { white-space:pre-wrap; word-break:break-word; font-size:11.5px; max-height:320px; overflow:auto; margin:6px 0 0; color:#a5f3fc; }
          .err { background:#450a0a; border:1px solid #ef4444; color:#fecaca; padding:8px; border-radius:8px; margin-bottom:10px; display:none; }
        </style>
        </head>
        <body>
        <div class="bar">
          <strong style="color:#22d3ee">🛠️ PS5 Agent 自我驗證 & Log 介面</strong>
          <span id="routeBadge" style="background:#1e293b;padding:4px 8px;border-radius:6px;">Route: -</span>
          <span id="healthBadge" style="background:#1e293b;padding:4px 8px;border-radius:6px;">-</span>
          <button class="purple" onclick="req('escalate_cloud')">☁️ 單發請教雲端</button>
          <button class="gray" onclick="req('restart_jev')">🔄 重啟本地 Jev</button>
          <button class="gray" onclick="req('clear_error')">🧹 清除錯誤</button>
          <button class="green" onclick="downloadLog()">💾 下載 JSONL Log</button>
          <a href="/" style="color:#38bdf8;margin-left:auto;">← 返回主控台</a>
        </div>
        <div id="errBox" class="err"></div>
        <div class="grid">
          <div class="box"><strong>⚡ 本地 Jev 最新紀錄 (/api/logs)</strong><pre id="localPre">-</pre></div>
          <div class="box"><strong>☁️ 雲端按需救援紀錄</strong><pre id="cloudPre">-</pre></div>
        </div>
        <div class="box" style="margin-top:10px;"><strong>📜 全系統時間軸 (最新 30 筆)</strong><pre id="tlPre">-</pre></div>
        <script>
        const captured = [];
        async function req(action, extra={}) {
          await fetch('/api/action', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action, ...extra})});
          poll();
        }
        function downloadLog() {
          const blob = new Blob([captured.map(x => JSON.stringify(x)).join('\\n')], {type:'application/x-ndjson'});
          const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
          a.download = 'ps5_self_verify_' + Date.now() + '.jsonl'; a.click();
        }
        async function poll() {
          try {
            const r = await fetch('/api/logs'); const d = await r.json();
            captured.push(d); if (captured.length > 300) captured.shift();
            document.getElementById('routeBadge').textContent = `🔀 Route: ${d.activeRoute} (雲端求助 ${d.cloudEscalationCount} 次)`;
            document.getElementById('healthBadge').textContent = `Video ${d.videoFPS}fps | AI ${d.aiFPS}fps | Jev ${d.slowLoopLatencyMs}ms (${d.localJevHealth})`;
            const eb = document.getElementById('errBox');
            if (d.errorMessage) { eb.style.display='block'; eb.textContent = '⚠️ ' + d.errorMessage; } else { eb.style.display='none'; }
            document.getElementById('localPre').textContent = JSON.stringify(d.localJevHistory, null, 2);
            document.getElementById('cloudPre').textContent = JSON.stringify(d.cloudHistory, null, 2);
            document.getElementById('tlPre').textContent = (d.timeline || []).map(e => `${e.ts} [${e.src}] ${e.detail} (${e.ms}ms)`).join('\\n');
          } catch(e) {}
        }
        setInterval(poll, 500); poll();
        </script>
        </body>
        </html>
        """
    }
}
